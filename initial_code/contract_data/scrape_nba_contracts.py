#%%
import re
import time
import random
import pandas as pd
import json
import os

from bs4 import BeautifulSoup
from datetime import datetime

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

from selenium.common.exceptions import (
    ElementClickInterceptedException,
    StaleElementReferenceException,
    WebDriverException,
)

#%%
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


def parse_salary(description):
    """
    Extract salary from a Spotrac transaction description.

    Examples:
    $1.24 million -> 1240000
    $2.9 million  -> 2900000
    $12 million   -> 12000000
    $950,000      -> 950000
    """

    if not description:
        return None

    patterns = [
        r'\$([\d,.]+)\s*(million|m)\b',
        r'\$([\d,]+)(?!\s*(?:million|m))'
    ]

    match = re.search(patterns[0], description, re.IGNORECASE)

    if match:
        amount = float(match.group(1).replace(",", ""))
        return int(amount * 1_000_000)

    match = re.search(patterns[1], description, re.IGNORECASE)

    if match:
        return int(match.group(1).replace(",", ""))

    return None


def parse_contract_length(description):
    """
    Extract contract duration.

    Examples:
    1 year contract -> 1
    2 year contract -> 2
    4 years contract -> 4
    """

    if not description:
        return None

    patterns = [
        r'\b(\d+)\s*[- ]?year\b',
        r'\b(\d+)\s*[- ]?yr\b',
        r'\b(\d+)\s*[- ]?years\b',
    ]

    for pattern in patterns:
        match = re.search(pattern, description, re.IGNORECASE)

        if match:
            return int(match.group(1))

    return None


def wait_for_table_ready(driver, wait, previous_first=None):
    """
    Wait until Spotrac's Filtering / Sorting loader disappears.
    If previous_first is provided, also wait for the
    first transaction to change.
    """

    loader = (
        By.XPATH,
        "//*[contains(text(), 'Filtering') "
        "and contains(text(), 'Sorting')]"
    )

    # Wait for the loader to disappear
    wait.until(
        EC.invisibility_of_element_located(loader)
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
            EC.invisibility_of_element_located(loader)
        )



def parse_contract_type(description):
    """Identify special contract types."""

    if not description:
        return None

    description_lower = description.lower()

    if "two-way" in description_lower:
        return "Two-way"

    if "exhibit 10" in description_lower:
        return "Exhibit 10"

    if "10-day" in description_lower:
        return "10-day"

    if "minimum" in description_lower:
        return "Minimum"

    if "rookie" in description_lower:
        return "Rookie"

    return "Standard"


def parse_transaction(row, page_number):
    """Extract all relevant information from one transaction row."""

    # Date
    date_element = row.select_one(".transaction-date")

    date_text = clean_text(date_element)

    date = None

    if date_text:
        date_text = date_text.split(" - ")[0].strip()

        try:
            date = datetime.strptime(
                date_text, "%b %d, %Y"
            ).date()
        except ValueError:
            pass

    # Team
    team_image = row.select_one(".transaction-logo img")

    team_abbr = (
        team_image.get("alt")
        if team_image else None
    )

    team_name = None

    team_link = row.select_one(".transaction-logo a")

    if team_link:
        team_name = team_link.get("aria-label", "")
        team_name = team_name.replace("View ", "").replace(
            " Overview", ""
        )

    # Transaction type
    transaction_type = clean_text(
        row.select_one(".transaction-type")
    )

    # Player
    player_element = row.select_one(
        ".transaction-player a"
    )

    player_name = None
    player_position = None
    player_url = None

    if player_element:
        player_text = clean_text(player_element)

        player_url = player_element.get("href")

        match = re.match(
            r"^(.*?)\s*\((.*?)\)$",
            player_text
        )

        if match:
            player_name = match.group(1).strip()
            player_position = match.group(2).strip()
        else:
            player_name = player_text

    # Description
    description = clean_text(
        row.select_one(".transaction-details small")
    )

    # Contract information
    salary = parse_salary(description)

    contract_length = parse_contract_length(
        description
    )

    contract_type = parse_contract_type(
        description
    )

    return {
        "date": date,
        "player": player_name,
        "position": player_position,
        "player_url": player_url,
        "team": team_name,
        "team_abbr": team_abbr,
        "transaction_type": transaction_type,
        "contract_length": contract_length,
        "salary": salary,
        "contract_type": contract_type,
        "is_extension": (
            transaction_type.lower() == "extension"
            if transaction_type else False
        ),
        "raw_description": description,
        "page": page_number
    }

def scrape_transactions(
    driver,
    url,
    max_pages=None,
    output_csv="contract_data.csv",
    progress_file="scraper_progress.json"
):
    # Load previous progress
    if os.path.exists(progress_file):
        with open(progress_file, "r") as f:
            progress = json.load(f)

        last_page = progress.get("last_page", 0)
    else:
        last_page = 0

    page_number = last_page + 1

    print(f"Resuming from page {page_number}...")

    # Load previously collected transactions
    if os.path.exists(output_csv):
        existing_data = pd.read_csv(output_csv)
    else:
        existing_data = pd.DataFrame()

    # Build URL for the page where we left off
    page_url = re.sub(
        r"/page/\d+/",
        f"/page/{page_number}/",
        url
    )

    driver.get(page_url)
    reject_cookies(driver)

    wait = WebDriverWait(driver, 20)

    previous_first_transaction = None

    while True:

        # Wait for transaction rows
        # Wait for the table to become usable
        wait_for_table_ready(
            driver,
            wait,
            previous_first_transaction
        )

        wait.until(
            EC.presence_of_all_elements_located(
                (By.CSS_SELECTOR, "li.transaction-row")
            )
        )

        # Parse current HTML
        soup = BeautifulSoup(
            driver.page_source,
            "html.parser"
        )

        rows = soup.select("li.transaction-row")

        if not rows:
            print("No transaction rows found.")
            break

        # Avoid accidentally scraping the same page twice
        first_transaction = clean_text(
            rows[0].select_one(".transaction-details")
        )

        # if first_transaction == previous_first_transaction:
        #     print("Page did not change. Stopping.")
        #     break

        previous_first_transaction = first_transaction

        # Extract transactions
        page_data = [
            parse_transaction(row, page_number)
            for row in rows
        ]

        page_df = pd.DataFrame(page_data)

        # Combine with previously collected transactions
        combined_df = pd.concat(
            [existing_data, page_df],
            ignore_index=True
        )

        # Avoid duplicates if a page was saved but progress
        # was not updated before an interruption
        if not combined_df.empty:
            combined_df = combined_df.drop_duplicates(
                subset=[
                    "date",
                    "player",
                    "team",
                    "transaction_type",
                    "raw_description"
                ],
                keep="first"
            )

        # Save CSV atomically to reduce corruption risk
        temp_csv = output_csv + ".tmp"
        combined_df.to_csv(temp_csv, index=False)
        os.replace(temp_csv, output_csv)

        existing_data = combined_df

        # Update progress only after saving the CSV
        progress = {
            "last_page": page_number,
            "total_transactions": len(existing_data),
            "last_updated": datetime.now().isoformat()
        }

        temp_progress = progress_file + ".tmp"

        with open(temp_progress, "w") as f:
            json.dump(progress, f, indent=4)

        os.replace(temp_progress, progress_file)

        print(
            f"Page {page_number}: "
            f"{len(page_data)} transactions collected. "
            f"Total saved: {len(existing_data)}"
        )

        # Optional page limit
        if max_pages and page_number >= max_pages:
            break

        # Find Next button
        next_button = driver.find_elements(
            By.CSS_SELECTOR,
            "button.transaction-page-button:not([disabled])"
        )

        next_button = [
            button for button in next_button
            if button.text.strip().lower().startswith("next")
        ]

        if not next_button:
            print("No next page. Scraping complete.")
            break

        # Remember the current page's first transaction
        old_first_transaction = first_transaction

        # Click next page
        try:
            next_button[0].click()

        except ElementClickInterceptedException:
            driver.execute_script(
                "arguments[0].click();",
                next_button[0]
            )

        # Wait for the next page to actually load
        wait_for_table_ready(
            driver,
            wait,
            old_first_transaction
        )

        page_number += 1

        # Polite delay
        time.sleep(random.uniform(1.0, 2.0))

    return existing_data


#%%

url = (
    "https://www.spotrac.com/nba/transactions/"
    "_/start/2006-11-01/end/2018-11-01/page/1/type/signed"
)

driver = webdriver.Chrome(
    options=get_default_chrome_options()
)

try:
    df = scrape_transactions(
        driver,
        url,
        max_pages=None
    )

finally:
    driver.quit()

print(df.head())

print("Total transactions:", len(df))

#%%

df.to_csv("contract_data.csv")