"""Capture genuine screenshots of the Streamlit app using Playwright (v2).

Requires a Kannada-capable system font (Noto Sans Kannada) so Kannada Unicode
renders correctly instead of square boxes. Captures: home (fixed metric
cards), live input filled with a Kannada sentence, positive/negative/neutral
predictions, batch CSV results, model performance, about, and the empty-input
validation warning.
"""
import subprocess, sys, time, os, signal
from pathlib import Path

PROJECT = Path("/workspace/app/kannada_english_sentiment")
OUT = Path("/workspace/app/Project_Report/evidence/screenshots")
OUT.mkdir(parents=True, exist_ok=True)
PORT = 8501
URL = f"http://localhost:{PORT}"
venv_python = str(PROJECT / ".venv" / "bin" / "python")

BATCH_CSV = Path("/tmp/report_batch.csv")
BATCH_CSV.write_text(
    "text\n"
    "Movie tumba chennagide!\n"
    "ನನಗೆ ಈ movie ತುಂಬಾ ಇಷ್ಟ ಆಯ್ತು.\n"
    "Service chennagilla, waste of money.\n"
    "Today college ide.\n",
    encoding="utf-8",
)

proc = subprocess.Popen(
    [venv_python, "-m", "streamlit", "run", "app.py",
     "--server.port", str(PORT), "--server.headless", "true",
     "--browser.gatherUsageStats=false"],
    cwd=str(PROJECT),
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, preexec_fn=os.setsid,
)

def wait_ready(timeout=40):
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(URL + "/healthz", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False

def nav(page, label):
    page.get_by_text(label, exact=True).first.click(timeout=10000)
    page.wait_for_timeout(3000)

def scroll_heading(page, text):
    page.evaluate(
        """(txt) => {
          const els = [...document.querySelectorAll('h1,h2,h3')];
          const t = els.find(e => e.textContent.includes(txt));
          if (t) t.scrollIntoView({block: 'start'});
        }""", text)
    page.wait_for_timeout(900)

def analyze(page, sentence):
    ta = page.locator("textarea").first
    ta.click(timeout=10000)
    ta.fill(sentence)
    page.wait_for_timeout(600)
    page.get_by_text("Analyze Sentiment", exact=False).first.click(timeout=10000)
    page.get_by_text("Prediction Result", exact=False).first.wait_for(timeout=20000)
    page.wait_for_timeout(4500)  # allow Plotly chart to render fully

try:
    ready = wait_ready()
    print("Server ready:", ready, flush=True)
    if not ready:
        sys.exit(1)

    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1400, "height": 950})
        page.goto(URL, wait_until="networkidle", timeout=60000)
        page.wait_for_timeout(4500)

        # Font check: Kannada must be available to Chromium
        font_ok = page.evaluate(
            """async () => {
              try {
                await document.fonts.load('16px "Noto Sans Kannada"', 'ನನಗೆ');
                return document.fonts.check('16px "Noto Sans Kannada"');
              } catch (e) { return false; }
            }""")
        print("Noto Sans Kannada available in browser:", font_ok, flush=True)

        # 1. Home (fixed Best Model / Test Accuracy cards)
        scroll_heading(page, "Kannada-English Code-Mixed")
        page.screenshot(path=str(OUT / "01_home.png"))
        print("Captured 01_home.png", flush=True)

        # 2. Live page with Kannada sentence filled (before analyzing)
        nav(page, "Live Sentiment Analysis")
        ta = page.locator("textarea").first
        ta.click(timeout=10000)
        ta.fill("ನನಗೆ ಈ movie ತುಂಬಾ ಇಷ್ಟ ಆಯ್ತು.")
        page.wait_for_timeout(700)
        page.screenshot(path=str(OUT / "02_live_input_kannada.png"))
        print("Captured 02_live_input_kannada.png", flush=True)

        # 3. Positive prediction (Kannada Unicode, code-mixed)
        page.get_by_text("Analyze Sentiment", exact=False).first.click(timeout=10000)
        page.get_by_text("Prediction Result", exact=False).first.wait_for(timeout=20000)
        page.wait_for_timeout(4500)
        scroll_heading(page, "Prediction Result")
        page.screenshot(path=str(OUT / "03_live_positive.png"))
        print("Captured 03_live_positive.png", flush=True)

        # 4. Negative prediction (code-mixed negation)
        ta = page.locator("textarea").first
        ta.scroll_into_view_if_needed()
        ta.click(timeout=10000)
        ta.fill("Service chennagilla, waste of money.")
        page.wait_for_timeout(600)
        page.get_by_text("Analyze Sentiment", exact=False).first.click(timeout=10000)
        page.wait_for_timeout(4500)
        scroll_heading(page, "Prediction Result")
        page.screenshot(path=str(OUT / "04_live_negative.png"))
        print("Captured 04_live_negative.png", flush=True)

        # 5. Neutral prediction (Romanized Kannada neutral)
        ta = page.locator("textarea").first
        ta.scroll_into_view_if_needed()
        ta.click(timeout=10000)
        ta.fill("Today college ide.")
        page.wait_for_timeout(600)
        page.get_by_text("Analyze Sentiment", exact=False).first.click(timeout=10000)
        page.wait_for_timeout(4500)
        scroll_heading(page, "Prediction Result")
        page.screenshot(path=str(OUT / "05_live_neutral.png"))
        print("Captured 05_live_neutral.png", flush=True)

        # 6. Empty-input validation warning
        ta = page.locator("textarea").first
        ta.scroll_into_view_if_needed()
        ta.click(timeout=10000)
        ta.fill("")
        page.get_by_text("Analyze Sentiment", exact=False).first.click(timeout=10000)
        page.wait_for_timeout(2500)
        page.screenshot(path=str(OUT / "06_empty_validation.png"))
        print("Captured 06_empty_validation.png", flush=True)

        # 7. Batch CSV upload + results (table, chart, download button)
        nav(page, "Batch Sentiment Analysis")
        page.locator("input[type='file']").first.set_input_files(str(BATCH_CSV), timeout=15000)
        page.wait_for_timeout(3500)
        page.get_by_text("Analyze Batch", exact=False).first.click(timeout=10000)
        page.wait_for_timeout(6000)
        scroll_heading(page, "Prediction Results")
        page.screenshot(path=str(OUT / "07_batch_results.png"))
        print("Captured 07_batch_results.png", flush=True)

        # 8. Model Performance (consistent Best Model / Val F1 / Test Accuracy)
        nav(page, "Model Performance")
        scroll_heading(page, "Model Performance")
        page.screenshot(path=str(OUT / "08_model_performance.png"))
        print("Captured 08_model_performance.png", flush=True)

        # 9. About
        nav(page, "About Project")
        page.wait_for_timeout(1500)
        page.screenshot(path=str(OUT / "09_about.png"))
        print("Captured 09_about.png", flush=True)

        browser.close()
    print("All screenshots done", flush=True)
finally:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    time.sleep(1)
    print("Server stopped", flush=True)
