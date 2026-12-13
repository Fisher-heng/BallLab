'use strict';
(() => {
  const el = id => document.getElementById(id);
  const panel = el('ai-panel'), status = el('ai-status'), input = el('ai-input');
  const log = el('ai-log'), settings = el('ai-settings'), content = el('content');
  const hasDocument = Boolean(document.body.dataset.file);
  const fileQuery = '?file=' + encodeURIComponent(document.body.dataset.file || '');
  const system = { role: 'system', content: '你是数学讲义编辑助手。用简体中文回答，输出 Markdown，行内公式用 $...$，独立公式用 $$...$$。' };
  let history = [], selection = '', working = null, config = null;
  const headers = { 'Content-Type': 'application/json', 'X-Mdmath': '1' };

  async function checked(response) {
    if (!response.ok) {
      const info = await response.json().catch(() => ({}));
      throw new Error(info.error || '请求失败（HTTP ' + response.status + '）');
    }
    return response;
  }
  function showConfig(data) {
    config = data;
    el('ai-base').value = data.api_base;
    el('ai-model-input').value = data.model;
    el('ai-model').textContent = data.configured ? '· ' + data.model : '';
    el('ai-key').value = '';
    el('ai-key').placeholder = data.has_key ? '已保存，留空可沿用同一服务的 Key' : '本机免密服务可留空';
    el('ai-forget').disabled = !data.has_key;
    settings.open = !data.configured;
  }
  async function saveConfig(clear) {
    const data = { api_base: el('ai-base').value, model: el('ai-model-input').value, api_key: clear ? '' : el('ai-key').value, clear_key: clear };
    try {
      const response = await checked(await fetch('/__ai_config', { method:'POST', headers, body:JSON.stringify(data) }));
      const next = await response.json();
      if (next.api_base !== config?.api_base || next.model !== config?.model) reset();
      showConfig(next);
      status.textContent = clear ? '已清除本机保存的 Key。' : '设置已保存。';
    } catch (err) { status.textContent = err.message; }
  }
  el('ai-form').onsubmit = e => { e.preventDefault(); saveConfig(false); };
  el('ai-forget').onclick = () => saveConfig(true);
  el('ai-btn').onclick = async () => {
    panel.hidden = false;
    document.body.classList.add('ai-open');
    el('ai-btn').setAttribute('aria-expanded','true');
    try { showConfig(await (await checked(await fetch('/__ai_config'))).json()); }
    catch (err) { status.textContent = err.message; }
  };
  el('ai-close').onclick = () => {
    panel.hidden = true;
    document.body.classList.remove('ai-open');
    el('ai-btn').setAttribute('aria-expanded','false');
    el('ai-btn').focus();
  };
  function setSelection(value) {
    selection = value;
    el('ai-context').hidden = !value;
    el('ai-context').querySelector('span').textContent = '引用：' + value.slice(0,120);
  }
  function formulaParent(node) {
    return (node.nodeType === 1 ? node : node.parentElement)?.closest('[data-tex]');
  }
  document.addEventListener('selectionchange', () => {
    const sel = window.getSelection();
    if (!hasDocument || !sel.rangeCount || sel.isCollapsed) return;
    const range = sel.getRangeAt(0).cloneRange();
    if (!content.contains(range.commonAncestorContainer)) return;
    const start = formulaParent(range.startContainer), end = formulaParent(range.endContainer);
    if (start) range.setStartBefore(start);
    if (end) range.setEndAfter(end);
    const fragment = range.cloneContents();
    for (const node of fragment.querySelectorAll('[data-tex]')) {
      node.replaceWith(node.dataset.delimiter + node.dataset.tex + node.dataset.delimiter);
    }
    for (const node of fragment.querySelectorAll('br,p,li,div')) node.append('\n');
    setSelection(fragment.textContent.trim());
  });
  el('ai-clear').onclick = () => setSelection('');
  function message(label, text) {
    const section = document.createElement('section'), title = document.createElement('strong'), body = document.createElement('div');
    title.textContent = label;
    body.className = 'plain';
    body.textContent = text;
    section.append(title,body);
    log.append(section);
    log.scrollTop = log.scrollHeight;
    return body;
  }
  function busy(on) {
    for (const id of ['ai-send','ai-explain','ai-polish','ai-check','ai-new']) el(id).disabled = on || (id === 'ai-check' && !hasDocument);
    for (const field of el('ai-form').elements) field.disabled = on;
    el('ai-forget').disabled = on || !config?.has_key;
    el('ai-stop').hidden = !on;
  }
  function reset() { history = []; log.replaceChildren(); status.textContent = ''; }
  el('ai-new').onclick = reset;
  el('ai-stop').onclick = () => working?.abort();

  async function readReply(response, append) {
    if (/application\/json/i.test(response.headers.get('content-type'))) {
      const json = await response.json();
      const text = json.choices?.[0]?.message?.content;
      if (typeof text === 'string') append(text);
      return;
    }
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = '', event = [], finished = false;
    function dispatch() {
      if (!event.length) return;
      const data = event.join('\n');
      event = [];
      if (data.trim() === '[DONE]') { finished = true; return; }
      const json = JSON.parse(data);
      if (json.error) throw new Error('服务在生成回答时返回错误。');
      const choice = json.choices?.[0];
      if (typeof choice?.delta?.content === 'string') append(choice.delta.content);
      if (choice?.finish_reason) finished = true;
    }
    function line(value) {
      if (!value) dispatch();
      else if (value.startsWith('data:')) event.push(value.slice(5).replace(/^ /,''));
    }
    try {
      while (!finished) {
        const { value, done } = await reader.read();
        if (done) { line(buffer.replace(/\r$/,'')); dispatch(); break; }
        buffer += value;
        const lines = buffer.split(/\r?\n/);
        buffer = lines.pop();
        for (const value of lines) line(value);
      }
      if (!finished) throw new Error('回答传输中断，已保留收到的文字。');
    } finally { await reader.cancel().catch(() => {}); }
  }

  async function send(action) {
    if (working) return;
    if (!config?.configured) { settings.open = true; status.textContent = '请先填写并保存接口设置。'; return; }
    const question = input.value.trim(), quoted = selection;
    if (action === 'ask' && !question) { input.focus(); return; }
    if (['explain','polish'].includes(action) && !quoted) { status.textContent = '请先在正文中选中文字或公式。'; return; }
    const prompts = { ask: question, explain: '请解释选区里各个公式的含义和作用。', polish: '请润色选区中的中文表述，原样保留 LaTeX 公式。', check: '请检查整篇 Markdown 的数学公式与表述，逐条给出修改建议。' };
    const controller = new AbortController();
    working = controller;
    busy(true);
    status.textContent = '正在请求…';
    let reply = '';
    try {
      const context = action === 'check' ? await (await checked(await fetch('/__source' + fileQuery, { signal:controller.signal }))).text() : quoted;
      const turn = { role:'user', content:prompts[action] + (context ? '\n\n' + context : '') };
      const messages = [system, ...history, turn];
      message('你', prompts[action] + (context ? (action === 'check' ? '（全文）' : '\n引用：' + context.slice(0,160)) : ''));
      const response = await checked(await fetch('/__ai', { method:'POST', headers, signal:controller.signal, body:JSON.stringify({ messages }) }));
      const out = message('AI', '');
      await readReply(response, part => {
        reply += part;
        const nearBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
        out.textContent = reply;
        if (nearBottom) log.scrollTop = log.scrollHeight;
      });
      if (!reply.trim()) throw new Error('模型没有返回可显示的文字。请检查模型是否支持 Chat Completions。');
      history.push(turn, { role:'assistant', content:reply });
      if (action === 'ask' && input.value.trim() === question) input.value = '';
      status.textContent = '';
      const rendered = await checked(await fetch('/__mdrender', { method:'POST', headers:{'X-Mdmath':'1'}, body:reply, signal:controller.signal }));
      out.innerHTML = await rendered.text();
      out.classList.remove('plain');
      const copy = document.createElement('button');
      copy.textContent = '复制 Markdown';
      copy.onclick = async () => {
        try { await navigator.clipboard.writeText(reply); status.textContent = '已复制回答和 LaTeX 源码。'; }
        catch { status.textContent = '浏览器未允许写入剪贴板。'; }
      };
      out.after(copy);
    } catch (err) {
      status.textContent = controller.signal.aborted ? '已停止生成。' : err.message;
    } finally { working = null; busy(false); }
  }
  for (const action of ['explain','polish','check']) el('ai-' + action).onclick = () => send(action);
  el('ai-send').onclick = () => send('ask');
  input.onkeydown = event => { if (!event.isComposing && (event.ctrlKey || event.metaKey) && event.key === 'Enter') { event.preventDefault(); send('ask'); } };
  busy(false);
})();
