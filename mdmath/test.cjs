'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const http = require('node:http');
const crypto = require('node:crypto');
const { spawn } = require('node:child_process');
const { once } = require('node:events');
const vm = require('node:vm');
const { mdToHtml } = require('./render');
const bs = String.fromCharCode(96);
const fence = bs.repeat(3);
const cases = [
  ['相邻公式', '$a$$b$', 2],
  ['中文、数字与下划线', '式$2x_i$，再算 $ y_j $。', 2],
  ['定界符内空格与中文相邻', '若$ x $成立，则$ y $也成立。', 2],
  ['括号定界符', '前\\(x_1\\)，后\\[a+b\\]。', 2],
  ['多行矩阵', '前文\n$$\n\\begin{aligned}\nx &= 1 \\\\\ny &= 2\n\\end{aligned}\n$$\n后文', 1],
  ['表格和引用', '| 项 | 值 |\n|---|---|\n| A | $v_i$ |\n\n> 公式 \\(a^2\\)', 2],
  ['代码、围栏和转义', bs + '$a$' + bs + '\n\n' + fence + 'tex\n$$b$$\n' + fence + '\n\n\\$5，另有 $c$', 1],
  ['缩进代码与字面占位符', '    $code$\n\n@@MATH12@@', 0],
  ['货币和数学', 'from $5 to $10 and $x$ afterwards', 1],
  ['公式内转义美元', '$x+\\$5$', 1],
];
for (const [name, source, count] of cases) test(name, () => {
  const html = mdToHtml(source);
  assert.equal((html.match(/class="katex"/g) || []).length,count,html);
  assert.doesNotMatch(html,/class="math-error"/);
});
test('错误公式独立回退，后文继续显示', () => {
  const html = mdToHtml('$\\notARealMacro{x}$ 和 $y$');
  assert.match(html,/class="math-error"/);
  assert.match(html,/data-tex="y"/);
});
test('金额后的公式保留正确的内容', () => {
  for (const src of ['from $5 to $10 and $x$ afterwards', '成本 $5.00；$x$']) {
    const html = mdToHtml(src);
    assert.match(html, /data-tex="x"/);
    assert.equal((html.match(/data-tex=/g) || []).length, 1);
  }
});

test('文件、编辑和 AI 服务', async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(),'mdmath-test-'));
  t.after(() => fs.rmSync(dir,{ recursive:true, force:true }));
  const a = path.join(dir,'甲 100%.md'), b = path.join(dir,'乙.md'), source = '# 甲\n\n$x^2$\n';
  fs.writeFileSync(a,source);
  fs.writeFileSync(b,'乙');
  const cfg = path.join(dir,'private','config.json');
  const app = spawn(process.execPath,[path.join(__dirname,'mdmath.js'),a],{
    env:{ ...process.env, MDMATH_PORT:'0', MDMATH_NO_OPEN:'1', MDMATH_CONFIG:cfg }, windowsHide:true
  });
  t.after(async () => { if (app.exitCode === null && app.signalCode === null) { const exit = once(app,'exit'); app.kill(); await exit; } });
  const [output] = await Promise.race([once(app.stdout,'data'), once(app,'exit').then(() => { throw Error('启动失败'); })]);
  const base = String(output).match(/http:\/\/127\.0\.0\.1:\d+/)[0];
  const get = url => fetch(base + url);
  const post = (url,body,extra) => fetch(base+url,{ method:'POST', headers:{ 'X-Mdmath':'1', ...extra }, body });
  const query = '?file=' + encodeURIComponent(a);
  await t.test('生成的阅读与编辑脚本可执行解析',async () => {
    for (const url of ['/', '/?edit=1']) {
      const html = await (await get(url)).text();
      for (const [,script] of html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)) new vm.Script(script);
    }
    new vm.Script(await (await get('/ui/assistant.js')).text());
  });
  await t.test('多个标签页选择、刷新和保存互相独立',async () => {
    await get('/?file=' + encodeURIComponent(b));
    await get('/?browse=1');
    assert.equal(await (await get('/__source'+query)).text(),source);
    assert.match(await (await get('/__html'+query)).text(),/class="katex"/);
    const version = crypto.createHash('sha256').update(source).digest('hex');
    const saved = await post('/__save'+query,'修改后：中文和 $x$',{ 'If-Match':version });
    assert.equal(saved.status,200);
    assert.equal(fs.readFileSync(a,'utf8'),'修改后：中文和 $x$');
    assert.equal(fs.readFileSync(b,'utf8'),'乙');
    assert.equal((await post('/__save'+query,'过期版本',{ 'If-Match':version })).status,409);
  });
  let mode = 'stream', sent;
  const mock = http.createServer(async (req,res) => {
    let body = '';
    for await (const chunk of req) body += chunk;
    sent = { url:req.url, auth:req.headers.authorization, ...JSON.parse(body) };
    if (mode === 'error') { res.writeHead(401); return res.end('private details'); }
    if (mode === 'json') { res.setHeader('Content-Type','application/json'); return res.end(JSON.stringify({ choices:[{message:{content:'答复'}}] })); }
    res.setHeader('Content-Type','text/event-stream');
    res.end('data: {"choices":[{"delta":{"content":"解答"}}]}\n\ndata: [DONE]\n\n');
  });
  mock.listen(0,'127.0.0.1');
  await once(mock,'listening');
  t.after(() => new Promise(resolve => { mock.close(resolve); mock.closeAllConnections(); }));
  const url = 'http://127.0.0.1:' + mock.address().port + '/v1';
  const set = fields => post('/__ai_config', JSON.stringify({ api_base:url, model:'fixture', ...fields }));
  await t.test('配置、密钥沿用与清除',async () => {
    const response = await set({ api_key:'test-only' });
    assert.equal(response.status,200);
    assert.doesNotMatch(await response.text(),/test-only/);
    await set({});
    assert.equal(JSON.parse(fs.readFileSync(cfg)).api_key,'test-only');
    assert.equal((await set({ api_base:'https://example.invalid/v1' })).status,400);
    await set({ clear_key:true });
    assert.equal(JSON.parse(fs.readFileSync(cfg)).api_key,'');
    await set({ api_key:'test-only', api_base:url+'/chat/completions' });
  });
  for (const kind of ['stream','json','error']) await t.test('模拟 AI ' + kind,async () => {
    mode = kind;
    const response = await post('/__ai',JSON.stringify({ messages:[{role:'user',content:'解释 $x$'}] }));
    assert.equal(sent.url,'/v1/chat/completions');
    assert.equal(sent.auth,'Bearer test-only');
    assert.equal(sent.messages[0].content,'解释 $x$');
    assert.equal(response.status,kind === 'error' ? 502 : 200);
    const body = await response.text();
    assert.match(body,kind === 'error' ? /401/ : kind === 'json' ? /答复/ : /解答/);
    assert.doesNotMatch(body,/private details/);
  });
});
