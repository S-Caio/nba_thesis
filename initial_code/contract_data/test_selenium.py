from selenium import webdriver
from selenium.webdriver.chrome.service import Service

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

from selenium.common.exceptions import (
    ElementClickInterceptedException,
    StaleElementReferenceException,
    WebDriverException,
    InvalidSessionIdException,
)
import time

options = webdriver.ChromeOptions()

options.add_argument("--headless=new")
options.add_argument("--no-sandbox")
options.add_argument("--disable-dev-shm-usage")
options.add_argument("--disable-gpu")

service = Service(
    log_output="chrome_test.log",
    service_args=["--verbose"]
)

def get_default_chrome_options():

    options = webdriver.ChromeOptions()

    # Essential for HPC / headless environments
    options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")

    # Stability
    options.add_argument("--disable-gpu")
    options.add_argument("--disable-extensions")
    options.add_argument("--disable-software-rasterizer")

    # Avoid shared-memory issues
    options.add_argument("--window-size=1400,1000")

    # Avoid unnecessary browser background processes
    options.add_argument("--disable-background-networking")
    options.add_argument("--disable-background-timer-throttling")

    # Accept cookie prompts
    options.unhandled_prompt_behavior = "accept"

    return options

LOWER = "translate(normalize-space(.),'ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz')"
REJECT_PHRASES = ["reject all", "decline all", "reject", "decline", "deny", "disagree"]

driver = webdriver.Chrome(
    options=get_default_chrome_options()
)

# driver = None





try:

    print("Chrome started")

    driver.get(
        "https://www.spotrac.com/nba/transactions/"
        "_/start/2015-11-01/end/2018-11-01/page/1/type/signed"
    )

    print("Spotrac loaded")

    time.sleep(5)

    print("Current URL:", driver.current_url)
    print("Page title:", driver.title)
    print("HTML length:", len(driver.page_source))

except WebDriverException as e:

    print("Browser error:", repr(e))

finally:

    try:
        driver.quit()
    except WebDriverException:
        pass