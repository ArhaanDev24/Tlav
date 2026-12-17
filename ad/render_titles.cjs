// Renders each scene of titles.html to PNG frames (transparent where the scene is laid over footage):
//   node render_titles.cjs <w> <h> <scenes.json> <out_dir> [fps]   ->  out_dir/s<i>/f0000.png ...
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
(async () => {
  const [w, h, spec, out, fps = '24'] = process.argv.slice(2);
  const here = __dirname, font = f => `data:font/ttf;base64,${fs.readFileSync(path.join(here, 'fonts', f)).toString('base64')}`;
  const scenes = JSON.parse(fs.readFileSync(spec));
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: +w, height: +h }, deviceScaleFactor: 1 });
  await page.goto('file://' + path.join(here, 'titles.html'));
  await page.evaluate(o => window.setup(o), { w: +w, h: +h, scenes, fonts: [['SG', '500', font(process.env.TITLE_FONT || 'SpaceGrotesk-500.ttf')], ['JB', '500', font(process.env.MONO_FONT || 'JetBrainsMono-500.ttf')]] });
  const el = await page.$('canvas');
  for (let i = 0; i < scenes.length; i++) {
    const dir = path.join(out, `s${i}`); fs.mkdirSync(dir, { recursive: true });
    const n = Math.round(scenes[i].dur * +fps);
    for (let f = 0; f < n; f++) {
      await page.evaluate(([i, t]) => window.draw(i, t), [i, f / +fps]);
      await el.screenshot({ path: path.join(dir, `f${String(f).padStart(4, '0')}.png`), omitBackground: true });
    }
  }
  await browser.close();
  console.log(`${scenes.length} scenes -> ${out}`);
})().catch(e => { console.error(e); process.exit(1); });
