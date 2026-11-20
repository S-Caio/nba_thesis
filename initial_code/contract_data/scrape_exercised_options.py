#%%
import re
import time
import random
import json
import os
from datetime import datetime

import pandas as pd
from bs4 import BeautifulSoup

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import (
    ElementClickInterceptedException,
    StaleElementReferenceException,
    WebDriverException,
)

#%% Browser / cookie helpers (same as the contract scraper)

def get_default_chrome_options():
    options = webdriver.ChromeOptions()
    options.add_argument("--no-sandbox")
    options.add_argument("--window-size=1400,1000")
    options.unhandled_prompt_behavior = "accept"
    return options


LOWER = "translate(normalize-space(.),'ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz')"
REJECT_PHRASES = ["reject all", "decline all", "reject", "decline", "deny", "disagree"]


def _try_click_reject(driver) -> bool:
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


#%% Parsing helpers

def clean_text(element):
    if element is None:
        return None
    return " ".join(element.get_text(" ", strip=True).split())


# Matches a dollar amount plus an optional "million" unit.
#  - Alt 1: comma-grouped numbers, tolerating a stray space after the comma
#           ("$922,000", "$922, 000", "$1,950,000")
#  - Alt 2: plain / decimal numbers ("$1.95", "$12", "$950")
AMOUNT_RE = re.compile(
    r"\$\s*(\d{1,3}(?:,\s?\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(million|mil|m)?\b",
    re.IGNORECASE,
)


def parse_salary(description):
    """
    Returns (salary_in_dollars, flag).

    Key rule: a number with comma grouping ("$922,000" / "$922, 000") is
    ALREADY in dollars, so a trailing "million" is a typo in the source text
    and is ignored. Only numbers WITHOUT comma grouping ("$1.95 million")
    get multiplied by 1,000,000.

    flag is None for clean parses, otherwise a short note you can filter on:
      - "ignored_million_unit": comma-grouped amount followed by "million"
      - "no_amount": no dollar amount found
      - "suspicious_low" / "suspicious_high": outside a plausible NBA range
    """
    if not description:
        return None, "no_amount"

    m = AMOUNT_RE.search(description)
    if not m:
        return None, "no_amount"

    num_str, unit = m.group(1), m.group(2)
    has_commas = "," in num_str
    value = float(re.sub(r"[,\s]", "", num_str))

    flag = None
    if has_commas:
        salary = int(round(value))
        if unit:
            flag = "ignored_million_unit"
    elif unit:
        salary = int(round(value * 1_000_000))
    else:
        salary = int(round(value))

    # Sanity checks (NBA option salaries: roughly $50k - $60M)
    if flag is None:
        if salary < 50_000:
            flag = "suspicious_low"
        elif salary > 60_000_000:
            flag = "suspicious_high"

    return salary, flag


def parse_option_season(description):
    """'... option for 2019-20' -> ('2019-20', 2019)"""
    if not description:
        return None, None
    m = re.search(r"\b(\d{4})\s*[-–/]\s*(\d{2,4})\b", description)
    if not m:
        return None, None
    start = int(m.group(1))
    end = m.group(2)
    end2 = end[-2:]
    return f"{start}-{end2}", start


def parse_option_action(description):
    """exercised / declined / picked up / etc."""
    if not description:
        return None
    d = description.lower()
    for key in ["exercised", "declined", "picked up", "waived", "opted out", "opted in"]:
        if key in d:
            return key
    return None


def parse_option_holder(description):
    """Who held the option: team / player / mutual (best-effort)."""
    if not description:
        return None
    d = description.lower()
    if "player option" in d:
        return "player"
    if "team option" in d:
        return "team"
    if "mutual" in d:
        return "mutual"
    if "qualifying" in d:
        return "qualifying"
    return None


def parse_team_from_description(description):
    """'San Antonio (SAS) exercised ...' -> ('San Antonio', 'SAS')"""
    if not description:
        return None, None
    m = re.match(r"^(.*?)\s*\(([A-Z]{2,4})\)", description)
    if m:
        return m.group(1).strip(), m.group(2)
    return None, None


def parse_player_id(player_url):
    if not player_url:
        return None
    m = re.search(r"/id/(\d+)", player_url)
    return int(m.group(1)) if m else None


def parse_option(row, page_number):
    """Extract one option-exercised row."""

    # Date ("Sep 27, 2018 - Option" -> 2018-09-27)
    date_text = clean_text(row.select_one(".transaction-date"))
    date = None
    if date_text:
        date_text = date_text.split(" - ")[0].strip()
        try:
            date = datetime.strptime(date_text, "%b %d, %Y").date().isoformat()
        except ValueError:
            pass

    # Team abbreviation (from logo alt / aria-label)
    team_image = row.select_one(".transaction-logo img")
    team_abbr = team_image.get("alt") if team_image else None

    team_link = row.select_one(".transaction-logo a")
    if not team_abbr and team_link:
        label = team_link.get("aria-label", "")
        team_abbr = label.replace("View ", "").replace(" Overview", "") or None

    transaction_type = clean_text(row.select_one(".transaction-type"))

    # Player
    player_el = row.select_one(".transaction-player a")
    player_name = player_position = player_url = None
    if player_el:
        player_text = clean_text(player_el)
        player_url = player_el.get("href")
        m = re.match(r"^(.*?)\s*\((.*?)\)$", player_text)
        if m:
            player_name, player_position = m.group(1).strip(), m.group(2).strip()
        else:
            player_name = player_text

    description = clean_text(row.select_one(".transaction-details small"))

    team_city, desc_abbr = parse_team_from_description(description)
    salary, salary_flag = parse_salary(description)
    season_label, season_start = parse_option_season(description)

    return {
        "date": date,
        "player": player_name,
        "player_id": parse_player_id(player_url),
        "position": player_position,
        "player_url": player_url,
        "team": team_city,
        "team_abbr": team_abbr or desc_abbr,
        "transaction_type": transaction_type,
        "option_action": parse_option_action(description),
        "option_holder": parse_option_holder(description),
        "option_salary": salary,
        "salary_flag": salary_flag,
        "option_season": season_label,
        "option_season_start": season_start,
        "raw_description": description,
        "page": page_number,
    }


#%% Waiting logic

LOADER = (
    By.XPATH,
    "//*[contains(text(), 'Filtering') and contains(text(), 'Sorting')]",
)


def wait_for_table_ready(driver, wait, previous_first=None):
    """Wait for Spotrac's loader to vanish; optionally wait for new page content."""
    wait.until(EC.invisibility_of_element_located(LOADER))

    if previous_first is not None:

        def first_transaction_changed(driver):
            try:
                rows = driver.find_elements(By.CSS_SELECTOR, "li.transaction-row")
                if not rows:
                    return False
                details = rows[0].find_element(
                    By.CSS_SELECTOR, ".transaction-details"
                ).text.strip()
                return details if details and details != previous_first else False
            except StaleElementReferenceException:
                return False

        wait.until(first_transaction_changed)
        wait.until(EC.invisibility_of_element_located(LOADER))


#%% Main scraper

DEDUPE_COLS = ["date", "player_id", "team_abbr", "option_season", "raw_description"]


def scrape_options(
    driver,
    url,
    max_pages=None,
    output_csv="option_data.csv",
    progress_file="option_scraper_progress.json",
):
    # Resume support
    last_page = 0
    if os.path.exists(progress_file):
        with open(progress_file) as f:
            last_page = json.load(f).get("last_page", 0)

    page_number = last_page + 1
    print(f"Resuming from page {page_number}...")

    existing_data = pd.read_csv(output_csv) if os.path.exists(output_csv) else pd.DataFrame()

    page_url = re.sub(r"/page/\d+/", f"/page/{page_number}/", url)
    driver.get(page_url)
    reject_cookies(driver)

    wait = WebDriverWait(driver, 20)
    previous_first_transaction = None

    while True:
        wait_for_table_ready(driver, wait, previous_first_transaction)
        wait.until(
            EC.presence_of_all_elements_located((By.CSS_SELECTOR, "li.transaction-row"))
        )

        soup = BeautifulSoup(driver.page_source, "html.parser")
        rows = soup.select("li.transaction-row")
        if not rows:
            print("No transaction rows found.")
            break

        first_transaction = clean_text(rows[0].select_one(".transaction-details"))
        previous_first_transaction = first_transaction

        page_df = pd.DataFrame([parse_option(r, page_number) for r in rows])

        combined_df = pd.concat([existing_data, page_df], ignore_index=True)
        combined_df = combined_df.drop_duplicates(subset=DEDUPE_COLS, keep="first")

        # Atomic CSV save
        tmp_csv = output_csv + ".tmp"
        combined_df.to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, output_csv)
        existing_data = combined_df

        # Update progress only after the CSV is safely written
        tmp_prog = progress_file + ".tmp"
        with open(tmp_prog, "w") as f:
            json.dump(
                {
                    "last_page": page_number,
                    "total_transactions": len(existing_data),
                    "last_updated": datetime.now().isoformat(),
                },
                f,
                indent=4,
            )
        os.replace(tmp_prog, progress_file)

        flagged = page_df["salary_flag"].notna().sum()
        print(
            f"Page {page_number}: {len(page_df)} options collected "
            f"({flagged} flagged). Total saved: {len(existing_data)}"
        )

        if max_pages and page_number >= max_pages:
            break

        # Next button
        buttons = driver.find_elements(
            By.CSS_SELECTOR, "button.transaction-page-button:not([disabled])"
        )
        next_button = [b for b in buttons if b.text.strip().lower().startswith("next")]
        if not next_button:
            print("No next page. Scraping complete.")
            break

        old_first = first_transaction
        try:
            next_button[0].click()
        except ElementClickInterceptedException:
            driver.execute_script("arguments[0].click();", next_button[0])

        wait_for_table_ready(driver, wait, old_first)
        page_number += 1
        time.sleep(random.uniform(1.0, 2.0))

    return existing_data


#%% Quick self-test of the salary parser (runs instantly, no browser needed)

def _selftest():
    cases = {
        "San Antonio (SAS) exercised $1.95 million option for 2019-20": 1_950_000,
        "Team (XXX) exercised $922,000 million option for 2010-11": 922_000,   # typo case
        "Team (XXX) exercised $922, 000 million option for 2010-11": 922_000,  # typo + space
        "Team (XXX) exercised $922,000 option for 2010-11": 922_000,
        "Team (XXX) exercised $12 million option for 2010-11": 12_000_000,
        "Team (XXX) exercised $1,950,000 million option for 2010-11": 1_950_000,
        "Team (XXX) exercised $4.5M option for 2010-11": 4_500_000,
    }
    for text, expected in cases.items():
        got, flag = parse_salary(text)
        assert got == expected, f"{text!r}: expected {expected}, got {got} ({flag})"
    assert parse_option_season("exercised $1.95 million option for 2019-20") == ("2019-20", 2019)
    print("Self-test passed.")


_selftest()

#%% Run

url = (
    "https://www.spotrac.com/nba/transactions/"
    "_/start/2006-10-01/end/2018-10-01/page/1/type/option-exercised"
)

driver = webdriver.Chrome(options=get_default_chrome_options())

try:
    df = scrape_options(driver, url, max_pages=None)
finally:
    driver.quit()

print(df.head())
print("Total options:", len(df))

#%% Review anything the parser wasn't sure about
AMOUNT_RE = re.compile(
    r"\$\s*(\d{1,3}(?:,\s?\d{3})+(?:\.\d+)?|\d*\.\d+|\d+)\s*(mil\w*|[mk](?![a-z]))?",
    re.IGNORECASE,
)

EARLY_TERMINATION_RE = re.compile(r"early\s+termination", re.IGNORECASE)


def parse_salary(description):
    """
    Returns (salary_in_dollars, flag).
 
    Rules:
      - Comma-grouped numbers ("$922,000" / "$922, 000") are ALREADY dollars;
        any trailing unit word is a typo and ignored.
      - "k" means thousands ("$875k" -> 875,000), and wins over a stray
        "million" ("$885k million" -> 885,000).
      - "million"/"mil"/"millon"/"m" means millions ("$.15 million" -> 150,000).
      - A bare number is taken as dollars.
 
    flag is None for clean parses, otherwise:
      - "ignored_million_unit": comma-grouped amount followed by a unit
      - "conflicting_units": k and million both appeared ("$885k million")
      - "no_amount": no dollar amount in the text
      - "suspicious_low" / "suspicious_high": outside ~$50k - $60M
    """
    if not description:
        return None, "no_amount"
 
    m = AMOUNT_RE.search(description)
    if not m:
        return None, "no_amount"
 
    num_str, unit = m.group(1), (m.group(2) or "").lower()
    has_commas = "," in num_str
    value = float(re.sub(r"[,\s]", "", num_str))
 
    flag = None
    if has_commas:
        salary = int(round(value))
        if unit:
            flag = "ignored_million_unit"
    elif unit == "k":
        salary = int(round(value * 1_000))
        # Look for a stray "million" right after, e.g. "$885k million option"
        if re.match(r"\s*mil", description[m.end():], re.IGNORECASE):
            flag = "conflicting_units"
    elif unit:  # mil* or m
        salary = int(round(value * 1_000_000))
    else:
        salary = int(round(value))
 
    if flag is None:
        if salary < 50_000:
            flag = "suspicious_low"
        elif salary > 60_000_000:
            flag = "suspicious_high"
 
    return salary, flag
 

def is_early_termination(description):
    return bool(description and EARLY_TERMINATION_RE.search(description))
 

def reparse_existing_csv(input_csv="option_data.csv", output_csv="option_data.csv"):
    """
    Re-applies the parsing rules to the raw_description already saved in the
    CSV: drops early terminations and recomputes salary / flag / season / action.
    """
    df = pd.read_csv(input_csv)
    before = len(df)
 
    df = df[~df["raw_description"].fillna("").map(is_early_termination)].copy()
 
    parsed = df["raw_description"].map(parse_salary)
    df["option_salary"] = parsed.map(lambda t: t[0]).astype("Int64")
    df["salary_flag"] = parsed.map(lambda t: t[1])
 
    df.to_csv(output_csv, index=False)
    print(f"Dropped {before - len(df)} early terminations; {len(df)} rows kept.")
    return df

df = reparse_existing_csv()

print(df["salary_flag"].value_counts(dropna=False))
display(df[df["salary_flag"].notna()][["date", "player", "option_salary", "salary_flag", "raw_description"]])
print(df[df["salary_flag"].notna()][["salary_flag", "raw_description"]])
# df[df["player"] == "Gilbert Arenas"]

# NOTE: no df.to_csv() needed at the end - scrape_options already saves
# option_data.csv after every page.
#%%