#!/usr/bin/env node
'use strict';
/*
 * mdmath — 数学友好的本地 Markdown 查看器
 *   - 渲染 Markdown（标题/列表/表格/GitHub 风格）
 *   - 用 KaTeX 预渲染 LaTeX 公式：$...$（行内）与 $$...$$（独立）
 *   - 实时重载：磁盘上的 .md 被修改后页面自动刷新（方便 AI agent / 手动编辑）
 *   - 离线可用：KaTeX 资源从本地 node_modules 提供
 *
 * 用法：
 *   mdmath <file.md>          查看 / 编辑单个文件（页面内点“编辑”进入 Typora 模式）
 *   mdmath <directory>        列出该目录下所有 .md 供选择
 *   mdmath                   查看当前目录
 * 编辑模式：在阅读页点“✎ 编辑（Typora 模式）”，基于 Vditor 即时渲染，Ctrl+S 写回原文件。
 */

const http = require('http');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const crypto = require('node:crypto');
const { execFile } = require('node:child_process');
const { mdToHtml, escapeHtml } = require('./render');
const { chat, readBody, requestJson, loadConfig, publicConfig, saveConfig, configPath, json, problem } = require('./ai');

const ROOT = __dirname;
const KATEX_DIR = path.join(ROOT, 'node_modules', 'katex', 'dist');
const VDITOR_DIR = path.join(ROOT, 'node_modules', 'vditor');
const AI_PANEL = fs.readFileSync(path.join(ROOT, 'assistant.html'), 'utf8');
const PORT = Number(process.env.MDMATH_PORT || 0);
const EDIT_MODE = process.argv.includes('--edit');
const NO_BROWSER = process.env.MDMATH_NO_OPEN === '1';
const revision = text => crypto.createHash('sha256').update(text).digest('hex');
const scriptValue = value => JSON.stringify(value).replace(/</g, '\\u003c');

function fatal(msg) {
  console.error(msg);
  try { fs.appendFileSync(path.join(os.tmpdir(), 'mdmath.log'), msg + '\n'); } catch {}
  if (!NO_BROWSER && process.platform === 'win32') execFile('msg.exe', [process.env.USERNAME, msg], { windowsHide:true }, () => {});
}

const PAGE_CSS = `
  :root { color-scheme: light; }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: #f7f7f5; color: #1f2328;
    font-family: -apple-system, "Segoe UI", "Noto Sans CJK SC", "Microsoft YaHei", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.75;
  }
  header {
    position: sticky; top: 0; z-index: 10;
    background: rgba(247,247,245,.92); backdrop-filter: blur(6px);
    border-bottom: 1px solid #e3e3e0; padding: 10px 20px;
    font-size: 13px; color: #57606a; display: flex; gap: 14px; align-items: center;
  }
  header b { color: #1f2328; }
  #content {
    max-width: 820px; margin: 28px auto 80px; padding: 0 24px;
    background: #fff; border: 1px solid #ececec; border-radius: 10px;
    box-shadow: 0 1px 3px rgba(0,0,0,.04); padding: 32px 40px;
  }
  #content h1, #content h2, #content h3 { line-height: 1.35; margin-top: 1.6em; }
  #content h2 { border-bottom: 1px solid #eee; padding-bottom: .3em; }
  #content code { background: #f0f0ee; padding: .15em .4em; border-radius: 4px; font-size: .9em; }
  #content pre { background: #f6f8fa; padding: 14px 16px; border-radius: 8px; overflow:auto; }
  #content pre code { background:none; padding:0; }
  #content blockquote { border-left: 4px solid #d0d7de; margin: 1em 0; padding: .2em 1em; color: #57606a; background:#fafafa; }
  #content table { border-collapse: collapse; width: 100%; margin: 1em 0; font-size: .95em; }
  #content th, #content td { border: 1px solid #d0d7de; padding: 7px 11px; text-align: left; }
  #content th { background: #f6f8fa; }
  #content img { max-width: 100%; }
  #content .katex-display { margin: 1em 0; overflow-x: auto; overflow-y: hidden; }
  mark { background: #fff3a3; padding: 0 .15em; border-radius: 3px; }
  .math-error { color: #b00020; }
  .index li { margin: .5em 0; }
  #status { margin-left:auto; font-size:12px; }
  #edit-btn, #browse-btn, #ai-btn { color:#1f6feb; text-decoration:none; background:#1f6feb14; padding:4px 10px; border-radius:6px; cursor:pointer; }
  #edit-btn:hover, #browse-btn:hover, #ai-btn:hover { background:#1f6feb28; }
`;

function fullPage(title, articleHtml, file, nonce, mtime) {
  const editHref = file ? `/?edit=1&file=${encodeURIComponent(file)}` : '/?edit=1';
  const reloadScript = file ? `<script nonce="${nonce}">
const fileQuery = "?file=" + encodeURIComponent(document.body.dataset.file);
(function(){
  var status = document.getElementById('status');
  var last = ${mtime || 0};
  function check(){
    fetch('/__mtime' + fileQuery).then(r=>{ if(!r.ok) throw Error(); return r.json(); }).then(function(d){
      if(d.mtime!==last) return reload().then(()=>{ last=d.mtime; });
    }).catch(function(){ status.textContent='断开'; });
  }
  function reload(){
    return fetch('/__html' + fileQuery).then(r=>{ if(!r.ok) throw Error(); return r.text(); }).then(function(h){
      document.getElementById('content').innerHTML=h;
      status.textContent='已刷新 '+new Date().toLocaleTimeString();
    });
  }
  check(); setInterval(check, 1000);
})();
</script>` : '';
  return `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escapeHtml(title)} · mdmath</title>
<link rel="stylesheet" href="/katex/katex.min.css">
<style>${PAGE_CSS}</style><link rel="stylesheet" href="/ui/assistant.css">
</head>
<body data-file="${escapeHtml(file || '')}">
<header>
  <span><b>mdmath</b> · 阅读模式（实时重载）</span>
  <a id="browse-btn" href="/?browse=1">📂 目录</a>
  ${file ? `<a id="edit-btn" href="${editHref}">✎ 编辑（Typora 模式）</a>` : ''}
  <button id="ai-btn" aria-controls="ai-panel" aria-expanded="false">AI 助手</button>
  <span id="status">已连接</span>
</header>
<div id="content">${articleHtml}</div>
${AI_PANEL}<script nonce="${nonce}" src="/ui/assistant.js"></script>
${reloadScript}</body>
</html>`;
}

// ---------- 编辑模式（Typora 式即时渲染，基于 Vditor + KaTeX）----------

function editPage(title, rawMarkdown, file, nonce) {
  const init = scriptValue(rawMarkdown);
  const fileJson = scriptValue(file || '');
  return `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escapeHtml(title)} · mdmath 编辑</title>
<link rel="stylesheet" href="/vditor/dist/index.css">
<style>
  body{margin:0;background:#fff;color:#1f2328;
    font-family:-apple-system,"Segoe UI","Noto Sans CJK SC","Microsoft YaHei",Roboto,Helvetica,Arial,sans-serif;}
  header{position:sticky;top:0;z-index:30;display:flex;gap:12px;align-items:center;
    padding:8px 16px;background:#f7f7f5;border-bottom:1px solid #e3e3e0;font-size:13px;color:#57606a;}
  header b{color:#1f2328;font-size:14px;}
  header a{color:#1f6feb;text-decoration:none;}
  /* Word-style layout: chrome stays visible; only document panes scroll. */
  html{height:100%;overflow:hidden;}
  body{height:100%;height:100dvh;overflow:hidden;display:flex;flex-direction:column;}
  body > header{position:relative;flex:0 0 auto;flex-wrap:wrap;}
  #editor{flex:1 1 0;min-height:0;min-width:0;width:100%;overflow:hidden;}
  #editor.vditor{display:flex;flex-direction:column;}
  #editor > .vditor-toolbar{flex:0 0 auto;position:relative;top:auto;z-index:10;}
  #editor > .vditor-content{flex:1 1 0;min-height:0;overflow:hidden;}
  #editor .vditor-ir,#editor .vditor-wysiwyg,#editor .vditor-sv{min-height:0;overflow:auto;}
  #editor .vditor-reset{scroll-padding-top:16px;}
  #editor.vditor--fullscreen{position:fixed;height:100dvh;z-index:100;}
  button{cursor:pointer;border:1px solid #d0d7de;background:#fff;border-radius:6px;padding:5px 12px;font-size:13px;}
  button.primary{background:#1f6feb;color:#fff;border-color:#1f6feb;}
  #status{margin-left:auto;font-size:12px;}
</style>
</head>
<body>
<header>
  <b>mdmath · Typora 模式</b>
  <button id="save" class="primary">保存 (Ctrl+S)</button>
  <a id="back" href="/?file=${file ? encodeURIComponent(file) : ''}">← 返回阅读</a>
  <a id="browse-btn" href="/?browse=1">📂 目录</a>
  <span id="status"></span>
</header>
<div id="editor"></div>
<script nonce="${nonce}" src="/vditor/dist/index.min.js"></script>
<script nonce="${nonce}">
var CURRENT_FILE = ${fileJson};
var version = ${scriptValue(revision(rawMarkdown))};
var saving = false;
var vditor = new Vditor('editor', {
  cdn: '/vditor',
  mode: 'ir',
  value: ${init},
  preview: { math: { engine: 'KaTeX', inlineDigit: true } },
  cache: { enable: false },
  toolbarConfig: { pin: true },
  after: function(){ document.getElementById('status').textContent='就绪 · 改完按 Ctrl+S 保存到原文件'; }
});
function save(){
  if (saving) return;
  saving = true;
  var md = vditor.getValue();
  var st = document.getElementById('status');
  st.textContent='保存中…';
  fetch('/__save?file=' + encodeURIComponent(CURRENT_FILE), {method:'POST', headers:{'Content-Type':'text/plain', 'X-Mdmath':'1', 'If-Match':version}, body: md})
    .then(function(r){return r.json();}).then(function(d){
      if(d.ok){ version=d.revision; st.textContent='已保存 '+new Date().toLocaleTimeString(); }
      else { st.textContent='保存失败：'+(d.error||''); }
    }).catch(function(e){ st.textContent='保存失败：'+e; }).finally(function(){ saving=false; });
}
document.getElementById('save').onclick=save;
window.addEventListener('keydown', function(e){
  if((e.ctrlKey||e.metaKey) && e.key.toLowerCase()==='s'){ e.preventDefault(); save(); }
});
</script>
</body>
</html>`;
}

// ---------- 目录索引页（单层列表 + 使用说明）----------

function indexPage(dir) {
  const files = fs.readdirSync(dir, { withFileTypes:true }).filter(f => f.isFile() && /\.(?:md|markdown)$/i.test(f.name)).map(f => f.name).sort((a,b) => a.localeCompare(b, 'zh-CN', {numeric:true}));
  const items = files.map(f => `<li><a href="/?file=${encodeURIComponent(path.join(dir, f))}">${escapeHtml(f)}</a></li>`).join('');
  const dirNote = escapeHtml(dir);
  return `<h1>mdmath · Markdown 查看器</h1>
<p>这是一个支持 LaTeX 数学公式的本地 Markdown 查看器（基于 KaTeX）。</p>
<p><b>如何打开一个 .md 文件：</b></p>
<ul>
  <li>右键 .md 文件 → “用 mdmath 打开”（安装后可用）；</li>
  <li>命令行：<code>mdmath 路径\\文件.md</code>；</li>
  <li>把 .md 文件拖到 <code>mdmath.cmd</code> 上；</li>
  <li>本页下方列出当前目录下的 .md 文件，点击即可阅读。</li>
</ul>
<p>当前目录：<code>${dirNote}</code></p>
<h2>本目录下的 Markdown 文件</h2>
<ul class="index">${items || '<li>（当前目录下没有 .md 文件）</li>'}</ul>`;
}

// ---------- 主流程 ----------

function resolveTarget() {
  // 跳过 -- 开头的选项（如 --edit），取第一个非选项参数
  const arg = process.argv.slice(2).find(a => !a.startsWith('--'));
  if (!arg) return process.cwd();
  const p = path.resolve(arg);
  return p;
}

function main() {
  const target = resolveTarget();
  if (!fs.existsSync(target)) {
    fatal('找不到文件或目录：' + target);
    process.exit(1);
  }
  let mdDir, mdFile = null;
  if (fs.statSync(target).isDirectory()) {
    mdDir = target;
  } else {
    mdFile = target;
    mdDir = path.dirname(target);
  }

  mdDir = fs.realpathSync(mdDir);
  function documentPath(u) {
    if (u.searchParams.get('browse') === '1') return null;
    const name = u.searchParams.get('file') || mdFile;
    if (!name) return null;
    const file = within(mdDir, path.resolve(mdDir, name));
    if (!/\.(?:md|markdown)$/i.test(file) || !fs.statSync(file).isFile()) throw problem(400, '请选择 Markdown 文件。');
    return file;
  }
  let lastReq = Date.now();
  setInterval(() => { if (Date.now() - lastReq > 30 * 60000) process.exit(0); }, 60000).unref();

  async function handle(req, res) {
    const base = 'http://' + req.headers.host;
    if (!['127.0.0.1','localhost'].some(h => req.headers.host === h + ':' + server.address().port)) throw problem(403, '无效的本机地址。');
    if (req.method === 'POST' && (req.headers['x-mdmath'] !== '1' || (req.headers.origin && req.headers.origin !== base))) throw problem(403, '请从本机 mdmath 页面发起操作。');
    const u = new URL(req.url, base);
    const pathname = decodeURIComponent(u.pathname);
    res.setHeader('X-Content-Type-Options','nosniff');
    res.setHeader('Referrer-Policy','no-referrer');
    res.setHeader('Cache-Control','no-store');
    if (req.method === 'POST') {
      if (pathname === '/__ai') return chat(req,res);
      if (pathname === '/__ai_config') return json(res,200,saveConfig(await requestJson(req)));
      if (pathname === '/__mdrender') {
        const body = await readBody(req);
        res.setHeader('Content-Type','text/html; charset=utf-8');
        return res.end(mdToHtml(body, '/files/', true));
      }
      if (pathname === '/__save') {
        const file = documentPath(u);
        if (!file) throw problem(400, '未选择文件。');
        const body = await readBody(req, 20 * 1024 * 1024);
        if (req.headers['if-match'] !== revision(fs.readFileSync(file,'utf8'))) throw problem(409,'文件已在其他窗口修改。请复制当前修改，再重新打开文件合并。');
        const tmp = file + '.' + crypto.randomUUID() + '.tmp';
        try {
          fs.writeFileSync(tmp, body, { flag:'wx', mode:fs.statSync(file).mode });
          fs.renameSync(tmp,file);
        } finally { fs.rmSync(tmp, { force:true }); }
        return json(res,200,{ ok:true, revision:revision(body) });
      }
      throw problem(404, '接口不存在。');
    }
    if (req.method !== 'GET') throw problem(405, '不支持该请求方式。');
    if (pathname === '/__ai_config') return json(res,200,publicConfig(loadConfig()));
    if (['/','/index.html','/__source','/__mtime','/__html'].includes(pathname)) {
      const file = documentPath(u);
      if (!file && pathname.startsWith('/__')) throw problem(400, '未选择文件。');
      const mtime = file && fs.statSync(file).mtimeMs;
      if (pathname === '/__mtime') return json(res,200,{ mtime });
      const raw = file && fs.readFileSync(file,'utf8');
      if (pathname === '/__source') { res.setHeader('Content-Type','text/plain; charset=utf-8'); return res.end(raw); }
      const title = path.basename(file || mdDir);
      const nonce = crypto.randomBytes(18).toString('base64');
      const edit = file && u.searchParams.get('edit') === '1';
      // Vditor dynamically loads its own bundled editor, locale and math scripts.
      const scripts = edit ? "'nonce-" + nonce + "' 'strict-dynamic' 'unsafe-eval'" : "'nonce-" + nonce + "'";
      res.setHeader('Content-Security-Policy', "script-src " + scripts + "; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; frame-src 'none'; connect-src 'self'");
      res.setHeader('Content-Type','text/html; charset=utf-8');
      if (edit && pathname !== '/__html') return res.end(editPage(title,raw,file,nonce));
      const relative = file && path.relative(mdDir,path.dirname(file)).split(path.sep).filter(Boolean).map(encodeURIComponent).join('/');
      const article = file ? mdToHtml(raw, '/files/' + (relative ? relative + '/' : '')) : indexPage(mdDir);
      return res.end(pathname === '/__html' ? article : fullPage(title,article,file,nonce,mtime));
    }
    if (['/ui/assistant.css','/ui/assistant.js'].includes(pathname)) return serveStatic(ROOT,pathname.slice(4),res);
    if (pathname.startsWith('/katex/')) return serveStatic(KATEX_DIR,pathname.slice(7),res);
    if (pathname.startsWith('/vditor/')) return serveStatic(VDITOR_DIR,pathname.slice(8),res);
    const rel = pathname.replace(/^\/(?:files\/)?/, '');
    const asset = within(mdDir,path.resolve(mdDir, rel));
    if (/\.(?:md|markdown)$/i.test(asset)) {
      res.writeHead(302, { Location:'/?file=' + encodeURIComponent(asset) });
      return res.end();
    }
    return serveStatic(mdDir,rel,res,true);
  }
  const server = http.createServer((req,res) => {
    lastReq = Date.now();
    handle(req,res).catch(err => {
      if (res.destroyed) return;
      if (res.headersSent) { res.destroy(); return; }
      const status = err.status || (err.code === 'ENOENT' || err.code === 'ENOTDIR' ? 404 : err instanceof URIError ? 400 : 500);
      json(res,status,{ ok:false, error:err.status ? err.message : status === 404 ? '找不到文件。' : '请求失败，请检查文件和访问权限。' });
    });
  });
  server.on('error', err => { fatal('服务启动失败：' + err.message); process.exitCode = 1; });

  server.listen(PORT, '127.0.0.1', () => {
    const addr = server.address();
    const url = `http://127.0.0.1:${addr.port}`;
    const openUrl = (EDIT_MODE && mdFile) ? `${url}/?edit=1&file=${encodeURIComponent(mdFile)}` : url;
    console.log('mdmath 服务已启动：' + url);
    if (mdFile) console.log('正在查看：' + mdFile);
    if (EDIT_MODE && mdFile) console.log('已直接以 Typora 编辑模式打开');
    try { fs.appendFileSync(path.join(os.tmpdir(), 'mdmath.log'), `[${new Date().toLocaleString()}] 启动成功 ${url} (${mdFile || mdDir})\n`, 'utf8'); } catch (e) { /* ignore */ }
    // 尝试打开默认浏览器（无图形界面时静默失败）
    if (NO_BROWSER) return;
    if (process.platform === 'win32') execFile('rundll32.exe', ['url.dll,FileProtocolHandler', openUrl], {windowsHide:true}, () => {});
    else execFile(process.platform === 'darwin' ? 'open' : 'xdg-open',[openUrl],() => {});
  });
}

function within(root, target) {
  const file = fs.realpathSync(target);
  const relative = path.relative(root,file);
  if (relative === '..' || relative.startsWith('..' + path.sep) || path.isAbsolute(relative)) throw problem(403, '文件位于打开目录之外。');
  return file;
}

async function serveStatic(root, rel, res, documentAsset = false) {
  const file = within(root,path.resolve(root,rel));
  if (documentAsset && (path.resolve(file).toLowerCase() === path.resolve(configPath).toLowerCase() || path.basename(file).toLowerCase() === 'mdmath.config.json')) throw problem(403, '私人配置文件。');
  const types = { '.css':'text/css', '.js':'application/javascript', '.woff':'font/woff', '.woff2':'font/woff2', '.ttf':'font/ttf', '.png':'image/png', '.gif':'image/gif', '.webp':'image/webp', '.jpg':'image/jpeg', '.jpeg':'image/jpeg', '.svg':'image/svg+xml', '.json':'application/json', '.pdf':'application/pdf' };
  const data = await fs.promises.readFile(file);
  if (documentAsset) res.setHeader('Content-Security-Policy', "sandbox; default-src 'none'; style-src 'unsafe-inline'");
  res.writeHead(200, { 'Content-Type':types[path.extname(file).toLowerCase()] || 'application/octet-stream' });
  res.end(data);
}

try { main(); } catch (err) { fatal('无法启动：' + err.message); process.exitCode = 1; }
