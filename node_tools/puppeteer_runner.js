// Puppeteer runner
// Reads a JSON payload from stdin and performs simple actions using puppeteer.
// Example payload:
// {"url":"https://example.com","action":"text","selector":"h1","headless":true}

const fs = require('fs');

async function main() {
  try {
    let input = '';
    process.stdin.setEncoding('utf8');
    process.stdin.on('data', chunk => input += chunk);
    process.stdin.on('end', async () => {
      if (!input) {
        console.error('No input');
        console.log(JSON.stringify({status: 'error', message: 'No input provided'}));
        process.exit(1);
      }
      let args;
      try { args = JSON.parse(input); } catch (e) {
        console.log(JSON.stringify({status: 'error', message: 'Invalid JSON input', diagnostic: e.message}));
        process.exit(1);
      }

      try {
        const puppeteer = require('puppeteer');
        const opts = {headless: args.headless !== false};
        if (args.executablePath) opts.executablePath = args.executablePath;
        const browser = await puppeteer.launch(opts);
        const page = await browser.newPage();

        if (args.viewport && args.viewport.width && args.viewport.height) {
          await page.setViewport({width: args.viewport.width, height: args.viewport.height});
        }

        const gotoOpts = {waitUntil: 'networkidle2'};
        if (args.timeout) gotoOpts.timeout = (args.timeout * 1000) || 30000;

        if (args.url) await page.goto(args.url, gotoOpts);

        let output = {};

        if (args.action === 'screenshot') {
          const path = args.path || '/tmp/puppeteer_screenshot.png';
          await page.screenshot({path: path, fullPage: !!args.fullPage});
          output.screenshot = path;
        } else if (args.action === 'text') {
          const sel = args.selector || 'body';
          output.text = await page.$eval(sel, el => el.innerText).catch(_ => null);
        } else if (args.action === 'html') {
          if (args.selector) {
            output.html = await page.$eval(args.selector, el => el.innerHTML).catch(_ => null);
          } else {
            output.html = await page.content();
          }
        } else if (args.action === 'evaluate') {
          // Evaluate arbitrary page function provided as a string. The string should be of form "() => { ... }" or "(arg) => ..."
          if (!args.script) {
            throw new Error('No script provided for evaluate action');
          }
          // eslint-disable-next-line no-new-func
          const fn = new Function('return (' + args.script + ')')();
          output.result = await page.evaluate(fn);
        } else {
          throw new Error('Unknown action: ' + args.action);
        }

        await browser.close();
        console.log(JSON.stringify({status: 'ok', output: output}));
        process.exit(0);

      } catch (err) {
        console.log(JSON.stringify({status: 'error', message: err && err.message, diagnostic: (err && err.stack)}));
        process.exit(2);
      }
    });

    // If nothing comes on stdin in some environments, end the stream explicitly after a short delay
    setTimeout(() => { try { process.stdin.emit('end'); } catch (e) {} }, 200);
  } catch (err) {
    console.log(JSON.stringify({status: 'error', message: String(err), diagnostic: (err && err.stack)}));
    process.exit(3);
  }
}

main();
