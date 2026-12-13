"""Capture genuine screenshots of the Streamlit app using Playwright."""
import subprocess, sys, time, os, signal
from pathlib import Path

PROJECT = Path("/workspace/app/kannada_english_sentiment")
OUT = Path("/workspace/app/Project_Report/evidence/screenshots")
OUT.mkdir(parents=True, exist_ok=True)
PORT = 8501
URL = f"http://localhost:{PORT}"

venv_python = str(PROJECT / ".venv" / "bin" / "python")

# Start Streamlit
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

try:
    ready = wait_ready()
    print("Server ready:", ready, flush=True)
    if not ready:
        print("Server failed to start")
        sys.exit(1)

    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1400, "height": 950})
        page.goto(URL, wait_until="networkidle", timeout=60000)
        page.wait_for_timeout(4000)

        # 1. Home page
        page.screenshot(path=str(OUT / "01_home.png"), full_page=True)
        print("Captured 01_home.png", flush=True)

        # Navigate to Live Sentiment Analysis via sidebar radio
        # Streamlit radio options: click the label text
        try:
            page.get_by_text("Live Sentiment Analysis", exact=True).first.click(timeout=8000)
            page.wait_for_timeout(3000)
            print("Navigated to Live page", flush=True)
        except Exception as e:
            print("Nav to Live failed:", e, flush=True)

        page.screenshot(path=str(OUT / "02_live_input.png"), full_page=True)
        print("Captured 02_live_input.png", flush=True)

        # Enter text and click Analyze
        try:
            # Click a textarea
            ta = page.locator("textarea").first
            ta.click(timeout=8000)
            ta.fill("ನನಗೆ ಈ movie ತುಂಬಾ ಇಷ್ಟ ಆಯ್ತು.")
            page.wait_for_timeout(800)
            page.get_by_text("Analyze Sentiment", exact=False).first.click(timeout=8000)
            page.wait_for_timeout(4000)
            print("Analyzed sentence", flush=True)
        except Exception as e:
            print("Analyze failed:", e, flush=True)

        page.screenshot(path=str(OUT / "03_live_result.png"), full_page=True)
        print("Captured 03_live_result.png", flush=True)

        # Navigate to Model Performance
        try:
            page.get_by_text("Model Performance", exact=True).first.click(timeout=8000)
            page.wait_for_timeout(3500)
            print("Navigated to Model Performance", flush=True)
        except Exception as e:
            print("Nav to Perf failed:", e, flush=True)

        page.screenshot(path=str(OUT / "04_model_performance.png"), full_page=True)
        print("Captured 04_model_performance.png", flush=True)

        # Navigate to About Project
        try:
            page.get_by_text("About Project", exact=True).first.click(timeout=8000)
            page.wait_for_timeout(3000)
            print("Navigated to About", flush=True)
        except Exception as e:
            print("Nav to About failed:", e, flush=True)

        page.screenshot(path=str(OUT / "05_about.png"), full_page=True)
        print("Captured 05_about.png", flush=True)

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
