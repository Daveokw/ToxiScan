let chromium;
try {
  chromium = require('playwright').chromium;
} catch (_) {
  // Playwright is installed in CI workflows; allowed to be absent in unit tests.
}

const DEFAULT_ALLOWED_HOST = 'toxiscan.streamlit.app';
const DEFAULT_APP_HEADING = 'ToxiScan';
const FAILURE_SCREENSHOT = 'keep_alive_screenshot.png';
const INITIAL_STATE_TIMEOUT_MS = 120000;
const WAKE_TIMEOUT_MS = 420000;
const WAKE_RECLICK_AFTER_MS = 60000;
const WAKE_RELOAD_AFTER_MS = 210000;
const CONNECTION_HOLD_MS = 15000;
const POLL_INTERVAL_MS = 1000;
const WAKE_CONTROL_PATTERN = /wake(?: up)?|back up|restart(?: this)? app|run(?: this)? app/i;
const TRANSIENT_HTTP_STATUSES = [403, 408, 429, 500, 502, 503, 504];

function resolvedHeading(defaultHeading = DEFAULT_APP_HEADING) {
  return (process.env.KEEP_ALIVE_APP_HEADING || defaultHeading).trim() || defaultHeading;
}

function validatedTarget(rawValue) {
  if (!rawValue) throw new Error('A target URL is required.');
  const target = new URL(rawValue);
  if (target.protocol !== 'https:') throw new Error('The availability check requires HTTPS.');
  const allowedHost = process.env.KEEP_ALIVE_ALLOWED_HOST || DEFAULT_ALLOWED_HOST;
  if (target.hostname !== allowedHost) throw new Error(`The target host must be ${allowedHost}.`);
  target.username = '';
  target.password = '';
  target.hash = '';
  return target.toString();
}

async function applicationIsReady(page, appHeading) {
  for (const frame of page.frames()) {
    const heading = frame.getByRole('heading').filter({ hasText: appHeading }).first();
    const appContainer = frame.locator('[data-testid="stAppViewContainer"]').first();
    if (await heading.isVisible().catch(() => false)
        && await appContainer.isVisible().catch(() => false)) {
      return true;
    }
  }
  return false;
}

async function visibleWakeControl(page) {
  for (const frame of page.frames()) {
    for (const role of ['button', 'link']) {
      const control = frame.getByRole(role, { name: WAKE_CONTROL_PATTERN }).first();
      if (await control.isVisible().catch(() => false)) return control;
    }
  }
  return null;
}

async function observedFrames(page) {
  const observations = [];
  for (const frame of page.frames()) {
    const text = await frame.locator('body').innerText().catch(() => '');
    observations.push(`${frame.url()} :: ${text.replace(/\s+/g, ' ').trim().slice(0, 160) || '[no body text]'}`);
  }
  return observations.join(' | ');
}

async function waitForState(page, timeoutMs, appHeading) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await applicationIsReady(page, appHeading)) return { state: 'ready' };
    const wakeControl = await visibleWakeControl(page);
    if (wakeControl) return { state: 'sleeping', wakeControl };
    await page.waitForTimeout(POLL_INTERVAL_MS);
  }
  throw new Error(`Neither the application nor a Streamlit wake-up control became visible. Observed frames: ${await observedFrames(page)}`);
}

async function waitForApplication(page, timeoutMs, appHeading) {
  const startedAt = Date.now();
  const deadline = startedAt + timeoutMs;
  let reclicked = false;
  let reloaded = false;
  while (Date.now() < deadline) {
    if (await applicationIsReady(page, appHeading)) return;
    const elapsed = Date.now() - startedAt;
    if (!reclicked && elapsed >= WAKE_RECLICK_AFTER_MS) {
      reclicked = true;
      const wakeControl = await visibleWakeControl(page);
      if (wakeControl) {
        console.log('The wake-up control is still visible after 60 seconds; clicking it once more.');
        await wakeControl.click({ timeout: 10000 }).catch(() => {});
      }
    }
    if (!reloaded && elapsed >= WAKE_RELOAD_AFTER_MS) {
      reloaded = true;
      console.log('The application is still booting after 3.5 minutes; reloading the page once.');
      await page.reload({ waitUntil: 'domcontentloaded', timeout: 45000 }).catch(() => {});
    }
    await page.waitForTimeout(POLL_INTERVAL_MS);
  }
  throw new Error(`The application did not become ready after the wake-up request. Observed frames: ${await observedFrames(page)}`);
}

async function openApp(page, target) {
  for (let attempt = 1; attempt <= 3; attempt += 1) {
    let failure;
    let response;
    try {
      response = await page.goto(target, { waitUntil: 'domcontentloaded', timeout: 45000 });
    } catch (error) {
      failure = error;
    }
    if (!failure) {
      const loadedUrl = new URL(page.url());
      if (loadedUrl.hostname === 'share.streamlit.io' || loadedUrl.pathname.startsWith('/-/login')) {
        throw new Error('The app redirected to Streamlit sign-in. Save the public sharing setting, then confirm it opens in an incognito window before running this availability check.');
      }
      if (!response || response.status() < 400) return;
      failure = new Error(`The app returned HTTP ${response.status()}.`);
      if (!TRANSIENT_HTTP_STATUSES.includes(response.status())) throw failure;
    }
    if (attempt === 3) throw failure;
    console.log(`${failure.message} Retrying in 10 seconds (${attempt}/3).`);
    await page.waitForTimeout(10000);
  }
}

async function openReadyApp(page, target, appHeading) {
  for (let attempt = 1; attempt <= 2; attempt += 1) {
    try {
      await openApp(page, target);
      return await waitForState(page, INITIAL_STATE_TIMEOUT_MS, appHeading);
    } catch (error) {
      if (attempt === 2) throw error;
      console.log(`The ${appHeading} interface was not detected (${error.message}). Reloading once in 15 seconds.`);
      await page.waitForTimeout(15000);
    }
  }
  throw new Error(`The ${appHeading} interface could not be verified after a reload.`);
}

async function run() {
  let browser;
  let page;
  try {
    const target = validatedTarget(process.argv[2]);
    const appHeading = resolvedHeading();
    console.log(`Starting the ${appHeading} availability check.`);
    if (!chromium) chromium = require('playwright').chromium;
    browser = await chromium.launch({ headless: true });
    const context = await browser.newContext();
    page = await context.newPage();
    const result = await openReadyApp(page, target, appHeading);
    if (result.state === 'sleeping') {
      console.log('The app is asleep; submitting the wake-up request.');
      await result.wakeControl.click({ timeout: 10000 });
      await waitForApplication(page, WAKE_TIMEOUT_MS, appHeading);
    }
    await page.waitForTimeout(CONNECTION_HOLD_MS);
    if (!(await applicationIsReady(page, appHeading))) {
      throw new Error('The application became unavailable during verification.');
    }
    console.log(`The ${appHeading} interface is visible and responsive.`);
  } catch (error) {
    console.error(`Availability check failed: ${error.message}`);
    process.exitCode = 1;
    if (page) {
      await page.screenshot({ path: FAILURE_SCREENSHOT, fullPage: true }).catch((err) => {
        console.error(`Failure screenshot could not be saved: ${err.message}`);
      });
    }
  } finally {
    if (browser) await browser.close();
  }
}

if (require.main === module) run();
module.exports = { validatedTarget, resolvedHeading };
