"""Chup anh 6 tab cua dashboard dang chay tren Streamlit Cloud (dung cho Phu luc E).
Can Edge + selenium. Output: 03_figures/dashboard/D1..D6.png"""
import time
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.edge.options import Options

ROOT = Path(__file__).resolve().parents[1]
URL = "https://gia-nghia-coffee-review-dashboard.streamlit.app/"
o = Options()
for a in ("--headless=new", "--disable-gpu", "--hide-scrollbars", "--window-size=1400,2300"):
    o.add_argument(a)
dr = webdriver.Edge(options=o)
dr.get(URL)
time.sleep(25)
def find_tabs():
    """Tim ngay trong iframe nao co thanh tab cua app (Streamlit Cloud boc app trong iframe)."""
    dr.switch_to.default_content()
    t = dr.find_elements(By.CSS_SELECTOR, '[role="tab"]')
    if t:
        return t
    for f in dr.find_elements(By.TAG_NAME, "iframe"):
        dr.switch_to.default_content()
        dr.switch_to.frame(f)
        t = dr.find_elements(By.CSS_SELECTOR, '[role="tab"]')
        if t:
            return t
    return []


tabs = find_tabs()
print(len(tabs), "tab")
for i, t in enumerate(tabs, 1):
    find_tabs()[i - 1].click()
    time.sleep(4)
    dr.save_screenshot(str(ROOT / f"03_figures/dashboard/D{i}.png"))
dr.quit()
