'use strict';

const { Marked, Renderer } = require('marked');
const katex = require('katex');

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  })[c]);
}

// Let Marked enter code spans, fences, links, lists and blockquotes before
// interpreting math in their respective inline/block contexts.
function formula(source, block) {
  const indent = block ? /^ {0,3}/.exec(source)[0].length : 0;
  const rest = source.slice(indent);
  const opener = /^(?:\$\$|\\\[|\\\(|\$)/.exec(rest)?.[0];
  if (!opener) return;
  const display = opener === '$$' || opener === '\\[';
  if (block && !display) return;
  const closer = ({ '\\[': '\\]', '\\(': '\\)' })[opener] || opener;
  for (let i = opener.length; i < rest.length; i++) {
    if (rest[i] === '\n' && (!display || rest[i + 1] === '\n')) return;
    if (rest.startsWith(closer, i)) {
      // e.g. "from $5 to $10" has two opening currency symbols.
      const tex = rest.slice(opener.length, i).trim();
      if (!tex) return;
      if (opener === '$' && /[\p{L}\d\\]/u.test(rest[i + 1] || '')) {
        const priceInProse = /^\d+(?:[.,]\d+)*(?:\s+\p{L}{2,}|[，。；;！])/u.test(tex);
        const nextPrice = /^\d/.test(tex) && /\s/.test(rest[i - 1]) && /\d/.test(rest[i + 1]);
        if (nextPrice || priceInProse) return;
      }
      let end = indent + i + closer.length;
      if (block) {
        const tail = /^[ \t]*(?:\n|$)/.exec(source.slice(end));
        if (!tail) return;
        end += tail[0].length;
      }
      return { type: block ? 'blockMath' : 'inlineMath', raw: source.slice(0, end), tex, display };
    }
    if (rest[i] === '\\') i++;
  }
}

function renderFormula({ tex, display }) {
  const source = escapeHtml(tex);
  const delimiter = display ? '$$' : '$';
  const attrs = ' data-tex="' + source + '" data-delimiter="' + delimiter + '"';
  try {
    const html = katex.renderToString(tex, { displayMode: display, strict: false, throwOnError: true, output: 'htmlAndMathml' });
    return '<span' + attrs + '>' + html + '</span>';
  } catch (error) {
    return '<code class="math-error"' + attrs + ' title="' + escapeHtml(error.message) + '">' + delimiter + source + delimiter + '</code>';
  }
}

const defaultRenderer = new Renderer();
function assetUrl(href, base) {
  if (/^(?:https?:|mailto:|#)/i.test(href)) return href;
  if (/^[\w+.-]+:|^[/\\]{2}/.test(href)) return '';
  return base + href.replace(/^\/+/, '');
}

const markdown = new Marked({
  extensions: [
    { name: 'blockMath', level: 'block', start(src) { return src.search(/^ {0,3}(?:\$\$|\\\[)/m); },
      tokenizer(src) { return formula(src, true); }, renderer: renderFormula },
    { name: 'inlineMath', level: 'inline', start(src) { return src.search(/\$|\\[([]/); },
      tokenizer(src) { return formula(src, false); }, renderer: renderFormula },
  ],
  renderer: {
    html(token) { return this.options.escapeRawHtml ? escapeHtml(token.text) : token.text; },
    link(token) { return defaultRenderer.link.call(this, { ...token, href: assetUrl(token.href, this.options.assetBase) }); },
    image(token) { return defaultRenderer.image.call(this, { ...token, href: assetUrl(token.href, this.options.assetBase) }); },
  }
});

function mdToHtml(source, assetBase = '/files/', escapeRawHtml = false) {
  return markdown.parse(source, { assetBase, escapeRawHtml });
}
module.exports = { mdToHtml, escapeHtml };
