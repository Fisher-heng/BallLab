'use strict';

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const crypto = require('node:crypto');
const http = require('node:http');
const https = require('node:https');
const { pipeline } = require('node:stream/promises');

const defaults = { api_base: 'https://api.bigmodel.cn/api/paas/v4', api_key: '', model: 'glm-4-flash' };
const configPath = process.env.MDMATH_CONFIG || path.join(process.env.LOCALAPPDATA || os.homedir(), 'mdmath', 'config.json');
const localHost = url => ['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname);

function problem(status, message) { return Object.assign(new Error(message), { status }); }
function json(res, status, body) {
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
  res.end(JSON.stringify(body));
}
async function readBody(req, limit = 4 * 1024 * 1024) {
  const chunks = [];
  let length = 0;
  for await (const chunk of req.iterator({ destroyOnReturn: false })) {
    length += chunk.length;
    if (length > limit) { req.resume(); throw problem(413, '内容过长，请缩小范围。'); }
    chunks.push(chunk);
  }
  return Buffer.concat(chunks).toString('utf8');
}
async function requestJson(req) {
  const raw = await readBody(req);
  try { return JSON.parse(raw); }
  catch { throw problem(400, '请求内容不是有效 JSON。'); }
}
function loadConfig() {
  try {
    const data = JSON.parse(fs.readFileSync(configPath, 'utf8').replace(/^\uFEFF/, ''));
    return { ...defaults, ...data };
  } catch (err) {
    if (err.code === 'ENOENT') return { ...defaults };
    throw problem(500, '无法读取本机 AI 配置，请检查 ' + configPath);
  }
}
function endpoint(base) {
  let url;
  try { url = new URL(base); } catch { throw problem(400, '请输入完整的服务地址。'); }
  if ((url.protocol !== 'https:' && !(url.protocol === 'http:' && localHost(url))) ||
      url.username || url.password || url.hash || url.search) {
    throw problem(400, '服务地址应为 HTTPS 或本机 HTTP，且不含凭据、片段或查询参数。');
  }
  url.pathname = url.pathname.replace(/\/+$/, '');
  if (!url.pathname.endsWith('/chat/completions')) url.pathname = url.pathname.replace(/\/$/, '') + '/chat/completions';
  return url;
}
function publicConfig(cfg) {
  const url = endpoint(cfg.api_base);
  return { api_base: cfg.api_base, model: cfg.model, has_key: !!cfg.api_key, configured: !!cfg.model && (!!cfg.api_key || localHost(url)) };
}
function saveConfig(input) {
  if (!input || typeof input.api_base !== 'string' || typeof input.model !== 'string' || !input.model.trim()) {
    throw problem(400, '请填写服务地址和模型名称。');
  }
  const api_base = input.api_base.trim();
  const url = endpoint(api_base);
  const old = loadConfig();
  const sameOrigin = new URL(old.api_base).origin === url.origin;
  const key = typeof input.api_key === 'string' ? input.api_key.trim() : '';
  const api_key = key || (!input.clear_key && sameOrigin ? old.api_key : '');
  if (/[\r\n]/.test(api_key)) throw problem(400, 'API Key 含有换行，请重新粘贴。');
  if (!api_key && !localHost(url) && !input.clear_key) throw problem(400, '请为这个服务填写 API Key。');
  const cfg = { api_base, api_key, model: input.model.trim() };
  fs.mkdirSync(path.dirname(configPath), { recursive: true });
  const tmp = configPath + '.' + crypto.randomUUID() + '.tmp';
  try {
    fs.writeFileSync(tmp, JSON.stringify(cfg, null, 2), { mode: 0o600, flag: 'wx' });
    fs.renameSync(tmp, configPath);
  } finally { fs.rmSync(tmp, { force: true }); }
  return publicConfig(cfg);
}

async function chat(req, res) {
  const { messages } = await requestJson(req) || {};
  if (!Array.isArray(messages) || !messages.length || messages.some(m => !m ||
    !['system','user','assistant'].includes(m.role) || typeof m.content !== 'string')) throw problem(400, '无效的对话内容。');
  if (messages.reduce((n, m) => n + m.content.length, 0) > 200000) throw problem(413, '对话超过 20 万字符，请新建对话或缩小选区。');
  const cfg = loadConfig();
  const url = endpoint(cfg.api_base);
  if (!publicConfig(cfg).configured) throw problem(400, '请先在「接口设置」填写模型和 API Key。');
  const headers = { 'Content-Type': 'application/json', Accept: 'text/event-stream, application/json' };
  if (cfg.api_key) headers.Authorization = 'Bearer ' + cfg.api_key;
  const controller = new AbortController();
  const cancel = () => controller.abort();
  res.on('close', cancel);
  if (res.destroyed) { res.off('close', cancel); return; }
  let upstream;
  try {
    upstream = await new Promise((resolve, reject) => {
      const client = (url.protocol === 'https:' ? https : http).request(url, {
        method: 'POST', headers, signal: controller.signal, timeout: 90000,
      }, resolve);
      client.once('timeout', () => client.destroy(problem(504, 'AI 服务在 90 秒内没有响应。')));
      client.once('error', reject);
      client.end(JSON.stringify({ model: cfg.model, messages, stream: true }));
    });
    const status = upstream.statusCode;
    if (status < 200 || status >= 300) {
      const hints = { 400: '检查模型和消息格式', 401: '检查 API Key', 403: '检查模型权限', 404: '检查接口地址和模型名', 429: '检查额度或稍后再试' };
      throw problem(502, 'AI 服务返回 HTTP ' + status + '，' + (hints[status] || '请检查服务状态') + '。');
    }
    const type = upstream.headers['content-type'] || '';
    const isStream = /text\/event-stream/i.test(type);
    if (!isStream && !/json/i.test(type)) throw problem(502, '服务未返回 Chat Completions 数据，请检查接口地址。');
    res.writeHead(200, { 'Content-Type': (isStream ? 'text/event-stream' : 'application/json') + '; charset=utf-8', 'Cache-Control': 'no-store' });
    await pipeline(upstream, res);
  } catch (err) {
    if (!res.destroyed) throw err.status ? err : problem(502, 'AI 连接中断，请检查网络和服务地址。');
  } finally {
    upstream?.destroy();
    res.off('close', cancel);
  }
}
module.exports = { chat, readBody, requestJson, loadConfig, publicConfig, saveConfig, configPath, json, problem };
