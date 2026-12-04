"""Selenium helpers shared by the Spotrac scrapers (contracts, options, waivers)."""
import time

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import (
    ElementClickInterceptedException,
    StaleElementReferenceException,
    WebDriverException,
)

# Spotrac's "Filtering / Sorting" loader
LOADER = (
    By.XPATH,
    "//*[contains(text(), 'Filtering') and contains(text(), 'Sorting')]",
)


def get_default_chrome_options():
    options = webdriver.ChromeOptions()
    options.add_argument("--no-sandbox")
    options.add_argument("--window-size=1400,1000")
    options.unhandled_prompt_behavior = "accept"
    return options


LOWER = "translate(normalize-space(.),'ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz')"


REJECT_PHRASES = ["reject all", "decline all", "reject", "decline", "deny", "disagree"]


def _try_click_reject(driver) -> bool:
    """Look for a reject button in the current browsing context and click it."""
    for phrase in REJECT_PHRASES:
        xpath = (
            f"//*[self::button or self::a or @role='button']"
            f"[contains({LOWER}, '{phrase}')]"
        )
        for el in driver.find_elements(By.XPATH, xpath):
            try:
                if el.is_displayed() and el.is_enabled():
                    print(f"Clicking: {el.text.strip()!r}")
                    try:
                        el.click()
                    except ElementClickInterceptedException:
                        driver.execute_script("arguments[0].click();", el)
                    return True
            except StaleElementReferenceException:
                continue
    return False


def reject_cookies(driver, timeout=15) -> bool:
    """Poll until a reject button appears (main page or any iframe) and click it."""
    end = time.time() + timeout
    while time.time() < end:
        try:
            driver.switch_to.default_content()
            if _try_click_reject(driver):
                return True
            for frame in driver.find_elements(By.TAG_NAME, "iframe"):
                try:
                    driver.switch_to.default_content()
                    driver.switch_to.frame(frame)
                    if _try_click_reject(driver):
                        driver.switch_to.default_content()
                        return True
                except WebDriverException:
                    continue
        except WebDriverException:
            pass
        finally:
            driver.switch_to.default_content()
        time.sleep(0.5)
    print("No reject button found (banner may not have appeared).")
    return False


def clean_text(element):
    """Extract clean text from a BeautifulSoup element."""
    if element is None:
        return None

    return " ".join(element.get_text(" ", strip=True).split())


def wait_for_table_ready(driver, wait, previous_first=None):
    """
    Wait until Spotrac's Filtering / Sorting loader disappears.
    If previous_first is provided, also wait for the
    first transaction to change.
    """

    # Wait for the loader to disappear
    wait.until(
        EC.invisibility_of_element_located(LOADER)
    )

    # If navigating to another page, wait for new content
    if previous_first is not None:

        def first_transaction_changed(driver):
            try:
                rows = driver.find_elements(
                    By.CSS_SELECTOR,
                    "li.transaction-row"
                )

                if not rows:
                    return False

                details = rows[0].find_element(
                    By.CSS_SELECTOR,
                    ".transaction-details"
                ).text.strip()

                return details if details and details != previous_first else False

            except StaleElementReferenceException:
                return False

        wait.until(first_transaction_changed)

        # Make sure the loader hasn't appeared again
        wait.until(
            EC.invisibility_of_element_located(LOADER)
        )
