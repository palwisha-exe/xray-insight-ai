"""Exercise the real sample-only application over two separate browser contexts."""
import asyncio
import os
import socket
import sys
import time
import urllib.request

import psutil
from playwright.async_api import async_playwright

URL = "http://127.0.0.1:8587"


def health():
    try:
        with urllib.request.urlopen(URL + "/_stcore/health", timeout=1) as response:
            return response.status == 200 and response.read().strip() == b"ok"
    except OSError:
        return False


async def click(page, name):
    await page.get_by_role("button", name=name, exact=True).first.click()


async def process(page, index, start):
    await page.goto(URL, wait_until="domcontentloaded")
    await click(page, "Load Sample Image")
    await page.get_by_text("Sample-only mode. Uploads are disabled.").wait_for()
    assert await page.locator("input[type=file]").count() == 0
    print(f"Session {index} sample ready: {time.monotonic()-start:.2f} s")
    await click(page, "Run Analysis")
    await click(page, "View model scores")
    await page.locator(".js-plotly-plot").first.wait_for()
    await click(page, "Generate Explanation")
    await click(page, "Open Explainability Studio")
    await page.get_by_text("Applied target").first.wait_for()
    assert not await page.locator('[data-testid="stException"]').count()
    print(f"Session {index} maps ready: {time.monotonic()-start:.2f} s")


async def main():
    assert os.getenv("XRAY_LOCAL") != "1"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 8587))
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(channel=os.getenv("LOCAL_CHROME"))
        pages = [await browser.new_page() for _ in range(2)]
        errors = []
        for page in pages:
            page.set_default_timeout(180000)
            page.on("pageerror", lambda err: errors.append(str(err)))
        start = time.monotonic()
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.headless=true", "--server.address=127.0.0.1",
            "--server.port=8587", "--server.fileWatcherType=none",
            "--server.disconnectedSessionTTL=5",
        )
        server = psutil.Process(proc.pid)
        def rss():
            return server.memory_info().rss / 2**20

        samples = []
        async def monitor():
            while proc.returncode is None:
                try:
                    samples.append(rss())
                except psutil.NoSuchProcess:
                    return
                await asyncio.sleep(.1)

        task = asyncio.create_task(monitor())
        try:
            while not await asyncio.to_thread(health):
                if proc.returncode is not None or time.monotonic()-start > 90:
                    raise RuntimeError("Streamlit startup failed")
                await asyncio.sleep(.15)
            print(f"Health ready: {time.monotonic()-start:.2f} s")
            await asyncio.gather(*(process(p, i, start) for i,p in enumerate(pages)))
            await click(pages[0], "Reset image")
            await pages[0].get_by_text("Load an authorised frontal radiograph").first.wait_for()
            await pages[1].get_by_text("Applied target").first.wait_for()
            print(f"Two sessions isolated. Server RSS before disconnect: {rss():.1f} MiB")
            for page in pages:
                await page.context.close()
            await asyncio.sleep(8)
            assert health() and not errors, errors
            print(f"Post-disconnect RSS: {rss():.1f} MiB")
        finally:
            if proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), 15)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                    raise
            await task
            await browser.close()
            print(f"Server peak sampled RSS: {max(samples, default=0):.1f} MiB")
            assert not server.is_running() and not health()
            print("Streamlit exited and health endpoint closed.")


if __name__ == "__main__":
    asyncio.run(main())
