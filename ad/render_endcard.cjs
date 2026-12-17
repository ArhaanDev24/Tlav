// Renders endcard.html to numbered PNG frames: node render_endcard.cjs <w> <h> <last_frame.png> <out_dir> [seconds] [fps]
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
(async () => {
  const [w, h, frame, out, secs = '8.6', fps = '24'] = process.argv.slice(2);
  const here = __dirname, d = (f, t) => `data:${t};base64,${fs.readFileSync(f).toString('base64')}`;
  const font = f => d(path.join(here, 'fonts', f), 'font/ttf');
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: +w, height: +h }, deviceScaleFactor: 1 });
  await page.goto('file://' + path.join(here, 'endcard.html'));
  // An optional theme JSON (THEME env) swaps the text, colours and fonts, e.g. for the LLIB ad.
  const theme = process.env.THEME ? JSON.parse(fs.readFileSync(process.env.THEME)) : null;
  const ff = (theme && theme.fonts) || { SG: 'SpaceGrotesk-700.ttf', IT: 'InterTight-500.ttf', JB: 'JetBrainsMono-500.ttf' };
  await page.evaluate(o => window.setup(o), {
    w: +w, h: +h, frame: d(frame, 'image/png'), theme,
    fonts: [['SG', '700', font(ff.SG)], ['IT', '500', font(ff.IT)], ['JB', '500', font(ff.JB)]],
  });
  const n = Math.round(+secs * +fps), el = await page.$('canvas');
  for (let i = 0; i < n; i++) {
    await page.evaluate(t => window.draw(t), i / +fps);
    await el.screenshot({ path: path.join(out, `f${String(i).padStart(4, '0')}.png`) });
  }
  await browser.close();
  console.log(`${n} frames -> ${out}`);
})().catch(e => { console.error(e); process.exit(1); });
