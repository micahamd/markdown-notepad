import { Extension, Mark, Node, mergeAttributes } from '@tiptap/core';
import Image from '@tiptap/extension-image';
import Table, { TableView } from '@tiptap/extension-table';
import TableCell from '@tiptap/extension-table-cell';
import TableHeader from '@tiptap/extension-table-header';
import type { Node as PMNode } from '@tiptap/pm/model';
import katex from 'katex';

export const TABLE_STYLES = ['modern', 'word-grid', 'apa', 'striped', 'accent-header'] as const;

// ---------------------------------------------------------------------------
// Module augmentation for custom TipTap commands
// ---------------------------------------------------------------------------

declare module '@tiptap/core' {
  interface Commands<ReturnType> {
    fontSize: {
      setFontSize: (fontSize: string) => ReturnType;
      unsetFontSize: () => ReturnType;
    };
    paragraphLayout: {
      setLineHeight: (lineHeight: string | number | null) => ReturnType;
      setSpaceBefore: (spaceBefore: number | null) => ReturnType;
      setSpaceAfter: (spaceAfter: number | null) => ReturnType;
      setIndent: (indent: number | null) => ReturnType;
    };
    customTable: {
      setTableStyle: (tableStyle: string) => ReturnType;
    };
    pageBreak: {
      setPageBreak: (orientation?: string | null) => ReturnType;
    };
    sectionBreak: {
      setSectionBreak: (orientation?: 'portrait' | 'landscape') => ReturnType;
    };
    mathInline: {
      setMathInline: (latex: string) => ReturnType;
    };
    mathBlock: {
      setMathBlock: (latex: string) => ReturnType;
    };
    comment: {
      setComment: (commentId: string) => ReturnType;
      unsetComment: (commentId: string) => ReturnType;
    };
  }
}

// ---------------------------------------------------------------------------
// 1. FontSize (extends textStyle)
// ---------------------------------------------------------------------------

export const FontSize = Extension.create({
  name: 'fontSize',

  addOptions() {
    return {
      types: ['textStyle'],
    };
  },

  addGlobalAttributes() {
    return [
      {
        types: this.options.types,
        attributes: {
          fontSize: {
            default: null,
            parseHTML: (element) => element.style.fontSize || null,
            renderHTML: (attributes) => {
              if (!attributes.fontSize) return {};
              return { style: `font-size: ${attributes.fontSize}` };
            },
          },
        },
      },
    ];
  },

  addCommands() {
    return {
      setFontSize:
        (fontSize: string) =>
        ({ chain }) => {
          return chain().setMark('textStyle', { fontSize }).run();
        },
      unsetFontSize:
        () =>
        ({ chain }) => {
          return chain().setMark('textStyle', { fontSize: null }).removeEmptyTextStyle().run();
        },
    };
  },
});

// ---------------------------------------------------------------------------
// 2. ParagraphLayout (lineHeight, spaceBefore, spaceAfter, indent)
// ---------------------------------------------------------------------------

function _formatPtOrCss(val: unknown): string | null {
  if (val === null || val === undefined || val === '') return null;
  if (typeof val === 'number') {
    return Number.isFinite(val) ? `${val}pt` : null;
  }
  const s = String(val).trim();
  if (!s) return null;
  if (/^-?\d+(?:\.\d+)?$/.test(s)) return `${s}pt`;
  return s;
}

export const ParagraphLayout = Extension.create({
  name: 'paragraphLayout',

  addOptions() {
    return {
      types: ['paragraph', 'heading'],
    };
  },

  addGlobalAttributes() {
    return [
      {
        types: this.options.types,
        attributes: {
          lineHeight: {
            default: null,
            parseHTML: (element) => {
              const raw = element.style.lineHeight;
              if (!raw) return null;
              const num = parseFloat(raw);
              return Number.isFinite(num) ? num : raw;
            },
            renderHTML: (attributes) => {
              if (attributes.lineHeight === null || attributes.lineHeight === undefined || attributes.lineHeight === '') {
                return {};
              }
              return { style: `line-height: ${attributes.lineHeight}` };
            },
          },
          spaceBefore: {
            default: null,
            parseHTML: (element) => {
              const raw = element.style.marginTop;
              if (!raw) return null;
              const num = parseFloat(raw);
              return Number.isFinite(num) ? num : null;
            },
            renderHTML: (attributes) => {
              const css = _formatPtOrCss(attributes.spaceBefore);
              return css ? { style: `margin-top: ${css}` } : {};
            },
          },
          spaceAfter: {
            default: null,
            parseHTML: (element) => {
              const raw = element.style.marginBottom;
              if (!raw) return null;
              const num = parseFloat(raw);
              return Number.isFinite(num) ? num : null;
            },
            renderHTML: (attributes) => {
              const css = _formatPtOrCss(attributes.spaceAfter);
              return css ? { style: `margin-bottom: ${css}` } : {};
            },
          },
          indent: {
            default: null,
            parseHTML: (element) => {
              const raw = element.style.marginLeft;
              if (!raw) return null;
              const num = parseFloat(raw);
              return Number.isFinite(num) ? num : null;
            },
            renderHTML: (attributes) => {
              if (attributes.indent === 0 || attributes.indent === '0') return {};
              const css = _formatPtOrCss(attributes.indent);
              return css ? { style: `margin-left: ${css}` } : {};
            },
          },
        },
      },
    ];
  },

  addCommands() {
    const updateForTypes =
      (attrPatch: Record<string, unknown>) =>
      ({ commands }: { commands: { updateAttributes: (type: string, attrs: Record<string, unknown>) => boolean } }) => {
        let applied = false;
        for (const t of this.options.types as string[]) {
          if (commands.updateAttributes(t, attrPatch)) {
            applied = true;
          }
        }
        return applied;
      };

    return {
      setLineHeight: (lineHeight: string | number | null) => {
        const val =
          lineHeight === null || lineHeight === ''
            ? null
            : typeof lineHeight === 'number'
              ? lineHeight
              : Number.isFinite(Number(lineHeight))
                ? Number(lineHeight)
                : lineHeight;
        return updateForTypes({ lineHeight: val });
      },
      setSpaceBefore: (spaceBefore: number | null) => updateForTypes({ spaceBefore }),
      setSpaceAfter: (spaceAfter: number | null) => updateForTypes({ spaceAfter }),
      setIndent: (indent: number | null) => updateForTypes({ indent }),
    };
  },
});

// ---------------------------------------------------------------------------
// 3. CustomTable, CustomTableCell & CustomTableHeader
// ---------------------------------------------------------------------------

class StyledTableView extends TableView {
  constructor(node: PMNode, cellMinWidth: number) {
    super(node, cellMinWidth);
    this.table.setAttribute('data-table-style', String(node.attrs?.tableStyle || 'modern'));
  }

  update(node: PMNode): boolean {
    const ok = super.update(node);
    if (ok) {
      this.table.setAttribute('data-table-style', String(node.attrs?.tableStyle || 'modern'));
    }
    return ok;
  }
}

export const CustomTable = Table.extend({
  addOptions() {
    return {
      ...this.parent?.(),
      View: StyledTableView,
    };
  },

  addAttributes() {
    return {
      ...this.parent?.(),
      tableStyle: {
        default: 'modern',
        parseHTML: (el) => el.getAttribute('data-table-style') || 'modern',
        renderHTML: (attrs) => ({ 'data-table-style': attrs.tableStyle || 'modern' }),
      },
    };
  },

  addNodeView() {
    return ({ node }) => new StyledTableView(node, this.options.cellMinWidth);
  },

  addCommands() {
    return {
      ...this.parent?.(),
      setTableStyle:
        (tableStyle: string) =>
        ({ commands }) => {
          return commands.updateAttributes('table', { tableStyle: tableStyle || 'modern' });
        },
    };
  },
});

export const CustomTableCell = TableCell.extend({
  addAttributes() {
    return {
      ...this.parent?.(),
      backgroundColor: {
        default: null,
        parseHTML: (element) => element.style.backgroundColor || element.getAttribute('data-background-color') || null,
        renderHTML: (attributes) => {
          if (!attributes.backgroundColor) return {};
          return { style: `background-color: ${attributes.backgroundColor}` };
        },
      },
    };
  },
});

export const CustomTableHeader = TableHeader.extend({
  addAttributes() {
    return {
      ...this.parent?.(),
      backgroundColor: {
        default: null,
        parseHTML: (element) => element.style.backgroundColor || element.getAttribute('data-background-color') || null,
        renderHTML: (attributes) => {
          if (!attributes.backgroundColor) return {};
          return { style: `background-color: ${attributes.backgroundColor}` };
        },
      },
    };
  },
});

// ---------------------------------------------------------------------------
// 4. ResizableImage (block image with aspect-ratio corner-drag resize + caption)
// ---------------------------------------------------------------------------

export const ResizableImage = Image.extend({
  inline: false,
  group: 'block',
  draggable: true,

  addOptions() {
    return {
      ...this.parent?.(),
      inline: false,
      allowBase64: true,
      HTMLAttributes: {},
    };
  },

  addAttributes() {
    return {
      ...this.parent?.(),
      width: {
        default: null,
        parseHTML: (el) => {
          const raw = el.getAttribute('width') || el.style.width;
          if (!raw) return null;
          const n = parseInt(raw, 10);
          return Number.isFinite(n) && n > 0 ? n : null;
        },
        renderHTML: (attrs) => (attrs.width ? { width: String(attrs.width) } : {}),
      },
      height: {
        default: null,
        parseHTML: (el) => {
          const raw = el.getAttribute('height') || el.style.height;
          if (!raw) return null;
          const n = parseInt(raw, 10);
          return Number.isFinite(n) && n > 0 ? n : null;
        },
        renderHTML: (attrs) => (attrs.height ? { height: String(attrs.height) } : {}),
      },
      align: {
        default: 'center',
        parseHTML: (el) => el.getAttribute('data-align') || 'center',
        renderHTML: (attrs) => (attrs.align ? { 'data-align': attrs.align } : {}),
      },
      wrap: {
        default: 'block',
        parseHTML: (el) => el.getAttribute('data-wrap') || 'block',
        renderHTML: (attrs) => (attrs.wrap ? { 'data-wrap': attrs.wrap } : {}),
      },
      caption: {
        default: null,
        parseHTML: (el) => el.getAttribute('data-caption') || null,
        renderHTML: (attrs) => (attrs.caption ? { 'data-caption': attrs.caption } : {}),
      },
    };
  },

  addNodeView() {
    return ({ node, editor, getPos }) => {
      let currentNode = node;

      const wrapper = document.createElement('figure');
      wrapper.className = 'resizable-image-wrapper';

      const box = document.createElement('div');
      box.className = 'resizable-image-box';

      const img = document.createElement('img');
      img.draggable = false;

      const handle = document.createElement('div');
      handle.className = 'resize-handle';
      handle.title = 'Drag to resize (preserves aspect ratio)';

      const captionEl = document.createElement('figcaption');
      captionEl.className = 'resizable-image-caption';

      box.appendChild(img);
      box.appendChild(handle);
      wrapper.appendChild(box);
      wrapper.appendChild(captionEl);

      const syncAttrs = (n: typeof node) => {
        const a = n.attrs;
        img.src = a.src || '';
        img.alt = a.alt || '';
        if (a.title) img.title = a.title;
        else img.removeAttribute('title');

        if (a.width) {
          img.style.width = `${a.width}px`;
          img.style.height = 'auto';
        } else {
          img.style.width = '';
          img.style.height = a.height ? `${a.height}px` : '';
        }

        const align = a.align || 'center';
        const wrap = a.wrap || 'block';
        wrapper.setAttribute('data-align', align);
        wrapper.setAttribute('data-wrap', wrap);

        if (a.caption) {
          captionEl.textContent = a.caption;
          captionEl.style.display = '';
        } else {
          captionEl.textContent = '';
          captionEl.style.display = 'none';
        }
      };

      syncAttrs(currentNode);

      let dragging = false;
      let startX = 0;
      let startW = 0;
      let aspectRatio = 1;
      let latestW = 0;
      let latestH = 0;

      const onMouseMove = (ev: MouseEvent) => {
        if (!dragging) return;
        const dx = ev.clientX - startX;
        latestW = Math.max(32, Math.round(startW + dx));
        latestH = Math.max(24, Math.round(latestW / aspectRatio));
        img.style.width = `${latestW}px`;
        img.style.height = 'auto';
      };

      const onMouseUp = () => {
        if (!dragging) return;
        dragging = false;
        wrapper.classList.remove('resizing');
        window.removeEventListener('mousemove', onMouseMove);
        window.removeEventListener('mouseup', onMouseUp);

        if (typeof getPos === 'function') {
          const pos = getPos();
          if (typeof pos === 'number') {
            const tr = editor.view.state.tr.setNodeMarkup(pos, undefined, {
              ...currentNode.attrs,
              width: latestW,
              height: latestH,
            });
            editor.view.dispatch(tr);
          }
        }
      };

      handle.addEventListener('mousedown', (ev: MouseEvent) => {
        ev.preventDefault();
        ev.stopPropagation();
        const rect = img.getBoundingClientRect();
        startW = Math.max(32, currentNode.attrs.width || Math.round(rect.width) || 200);
        const curH = Math.max(24, currentNode.attrs.height || Math.round(rect.height) || 150);
        if (img.naturalWidth > 0 && img.naturalHeight > 0) {
          aspectRatio = img.naturalWidth / img.naturalHeight;
        } else {
          aspectRatio = startW / curH;
        }
        startX = ev.clientX;
        latestW = startW;
        latestH = Math.round(startW / aspectRatio);
        dragging = true;
        wrapper.classList.add('resizing');
        window.addEventListener('mousemove', onMouseMove);
        window.addEventListener('mouseup', onMouseUp);
      });

      return {
        dom: wrapper,
        update(updatedNode) {
          if (updatedNode.type !== currentNode.type) return false;
          currentNode = updatedNode;
          syncAttrs(currentNode);
          return true;
        },
        selectNode() {
          wrapper.classList.add('ProseMirror-selectednode');
        },
        deselectNode() {
          wrapper.classList.remove('ProseMirror-selectednode');
        },
        ignoreMutation() {
          return true;
        },
        destroy() {
          window.removeEventListener('mousemove', onMouseMove);
          window.removeEventListener('mouseup', onMouseUp);
        },
      };
    };
  },
});

// ---------------------------------------------------------------------------
// 5. PageBreak & SectionBreak (sheet-break-gap NodeViews)
// ---------------------------------------------------------------------------

export const PageBreak = Node.create({
  name: 'pageBreak',
  group: 'block',
  atom: true,
  selectable: true,
  draggable: false,

  addAttributes() {
    return {
      orientation: {
        default: null,
        parseHTML: (el) => {
          const v = el.getAttribute('data-orientation');
          return v === 'portrait' || v === 'landscape' ? v : null;
        },
        renderHTML: (attrs) => (attrs.orientation ? { 'data-orientation': attrs.orientation } : {}),
      },
    };
  },

  parseHTML() {
    return [{ tag: 'div[data-type="page-break"]' }];
  },

  renderHTML({ HTMLAttributes }) {
    return [
      'div',
      mergeAttributes(HTMLAttributes, { 'data-type': 'page-break', class: 'page-break-node sheet-break-gap' }),
    ];
  },

  addCommands() {
    return {
      setPageBreak:
        (orientation?: string | null) =>
        ({ commands }) => {
          return commands.insertContent({
            type: this.name,
            attrs: { orientation: orientation ?? null },
          });
        },
    };
  },

  addNodeView() {
    return ({ node }) => {
      let currentNode = node;
      const dom = document.createElement('div');
      dom.className = 'page-break-node sheet-break-gap';
      dom.setAttribute('data-type', 'page-break');
      dom.contentEditable = 'false';

      const footer = document.createElement('div');
      footer.className = 'sheet-break-footer';
      const footerText = document.createElement('span');
      footerText.className = 'sheet-break-footer-text';
      footerText.textContent = document.getElementById('page-footer')?.textContent || '';
      const pageNumEl = document.createElement('span');
      pageNumEl.className = 'sheet-break-page-num';
      footer.appendChild(footerText);
      footer.appendChild(pageNumEl);

      const band = document.createElement('div');
      band.className = 'sheet-break-band';
      const badge = document.createElement('span');
      badge.className = 'page-break-badge';
      const label = document.createElement('span');
      label.className = 'page-break-label';
      label.textContent = 'Page Break';
      badge.appendChild(label);
      band.appendChild(badge);

      const header = document.createElement('div');
      header.className = 'sheet-break-header';
      const headerText = document.createElement('span');
      headerText.className = 'sheet-break-header-text';
      headerText.textContent = document.getElementById('page-header')?.textContent || '';
      header.appendChild(headerText);

      dom.appendChild(footer);
      dom.appendChild(band);
      dom.appendChild(header);

      const sync = (n: typeof node) => {
        const ori = n.attrs.orientation;
        if (ori === 'portrait' || ori === 'landscape') {
          dom.setAttribute('data-orientation', ori);
        } else {
          dom.removeAttribute('data-orientation');
        }
      };

      sync(currentNode);

      return {
        dom,
        update(updatedNode) {
          if (updatedNode.type !== currentNode.type) return false;
          currentNode = updatedNode;
          sync(currentNode);
          return true;
        },
        selectNode() {
          dom.classList.add('ProseMirror-selectednode');
        },
        deselectNode() {
          dom.classList.remove('ProseMirror-selectednode');
        },
        ignoreMutation() {
          return true;
        },
      };
    };
  },
});

export const SectionBreak = Node.create({
  name: 'sectionBreak',
  group: 'block',
  atom: true,
  selectable: true,
  draggable: false,

  addAttributes() {
    return {
      orientation: {
        default: 'landscape',
        parseHTML: (el) => (el.getAttribute('data-orientation') === 'portrait' ? 'portrait' : 'landscape'),
        renderHTML: (attrs) => ({ 'data-orientation': attrs.orientation === 'portrait' ? 'portrait' : 'landscape' }),
      },
      breakType: {
        default: 'nextPage',
        parseHTML: (el) => el.getAttribute('data-break-type') || 'nextPage',
        renderHTML: (attrs) => ({ 'data-break-type': attrs.breakType || 'nextPage' }),
      },
    };
  },

  parseHTML() {
    return [{ tag: 'div[data-type="section-break"]' }];
  },

  renderHTML({ HTMLAttributes }) {
    return [
      'div',
      mergeAttributes(HTMLAttributes, { 'data-type': 'section-break', class: 'section-break-node sheet-break-gap' }),
    ];
  },

  addCommands() {
    return {
      setSectionBreak:
        (orientation: 'portrait' | 'landscape' = 'landscape') =>
        ({ commands }) => {
          return commands.insertContent({
            type: this.name,
            attrs: {
              orientation: orientation === 'portrait' ? 'portrait' : 'landscape',
              breakType: 'nextPage',
            },
          });
        },
    };
  },

  addNodeView() {
    return ({ node, editor, getPos }) => {
      let currentNode = node;
      const dom = document.createElement('div');
      dom.className = 'section-break-node sheet-break-gap';
      dom.setAttribute('data-type', 'section-break');
      dom.contentEditable = 'false';

      const footer = document.createElement('div');
      footer.className = 'sheet-break-footer';
      const footerText = document.createElement('span');
      footerText.className = 'sheet-break-footer-text';
      footerText.textContent = document.getElementById('page-footer')?.textContent || '';
      const pageNumEl = document.createElement('span');
      pageNumEl.className = 'sheet-break-page-num';
      footer.appendChild(footerText);
      footer.appendChild(pageNumEl);

      const band = document.createElement('div');
      band.className = 'sheet-break-band';
      const badge = document.createElement('span');
      badge.className = 'section-break-badge';
      const label = document.createElement('span');
      label.className = 'page-break-label';
      label.textContent = 'Section Break (Next Page)';

      const pill = document.createElement('button');
      pill.type = 'button';
      pill.className = 'page-break-pill';
      pill.title = 'Click to toggle section orientation (Portrait / Landscape)';

      badge.appendChild(label);
      badge.appendChild(pill);
      band.appendChild(badge);

      const header = document.createElement('div');
      header.className = 'sheet-break-header';
      const headerText = document.createElement('span');
      headerText.className = 'sheet-break-header-text';
      headerText.textContent = document.getElementById('page-header')?.textContent || '';
      header.appendChild(headerText);

      dom.appendChild(footer);
      dom.appendChild(band);
      dom.appendChild(header);

      const sync = (n: typeof node) => {
        const ori = n.attrs.orientation === 'portrait' ? 'portrait' : 'landscape';
        const breakType = String(n.attrs.breakType || 'nextPage');
        dom.setAttribute('data-orientation', ori);
        dom.setAttribute('data-break-type', breakType);
        pill.textContent = ori === 'landscape' ? 'Landscape' : 'Portrait';
        pill.dataset.orientation = ori;
      };

      sync(currentNode);

      pill.addEventListener('click', (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        if (typeof getPos !== 'function') return;
        const pos = getPos();
        if (typeof pos !== 'number') return;
        const cur = currentNode.attrs.orientation === 'portrait' ? 'portrait' : 'landscape';
        const next: 'portrait' | 'landscape' = cur === 'landscape' ? 'portrait' : 'landscape';
        const tr = editor.view.state.tr.setNodeMarkup(pos, undefined, {
          ...currentNode.attrs,
          orientation: next,
        });
        editor.view.dispatch(tr);
      });

      return {
        dom,
        update(updatedNode) {
          if (updatedNode.type !== currentNode.type) return false;
          currentNode = updatedNode;
          sync(currentNode);
          return true;
        },
        selectNode() {
          dom.classList.add('ProseMirror-selectednode');
        },
        deselectNode() {
          dom.classList.remove('ProseMirror-selectednode');
        },
        ignoreMutation() {
          return true;
        },
      };
    };
  },
});

// ---------------------------------------------------------------------------
// 6. MathInline & MathBlock (KaTeX offline rendering + click-to-edit)
// ---------------------------------------------------------------------------

function renderKatexSafe(latex: string, displayMode: boolean): string {
  const expr = (latex || '').trim() || (displayMode ? 'E = mc^2' : 'x');
  try {
    return katex.renderToString(expr, {
      throwOnError: false,
      displayMode,
      strict: false,
    });
  } catch {
    return expr.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }
}

export const MathInline = Node.create({
  name: 'mathInline',
  inline: true,
  group: 'inline',
  atom: true,
  selectable: true,

  addAttributes() {
    return {
      latex: {
        default: '',
        parseHTML: (el) => el.getAttribute('data-latex') || el.textContent || '',
        renderHTML: (attrs) => ({ 'data-latex': attrs.latex || '' }),
      },
    };
  },

  parseHTML() {
    return [{ tag: 'span[data-type="math-inline"]' }];
  },

  renderHTML({ HTMLAttributes }) {
    return ['span', mergeAttributes(HTMLAttributes, { 'data-type': 'math-inline', class: 'math-inline' })];
  },

  addCommands() {
    return {
      setMathInline:
        (latex: string) =>
        ({ commands }) => {
          return commands.insertContent({ type: this.name, attrs: { latex } });
        },
    };
  },

  addNodeView() {
    return ({ node, editor, getPos }) => {
      let currentNode = node;
      const dom = document.createElement('span');
      dom.className = 'math-inline';
      dom.setAttribute('data-type', 'math-inline');
      dom.title = 'Click to edit LaTeX formula';
      dom.contentEditable = 'false';

      const sync = (n: typeof node) => {
        const latex = String(n.attrs.latex || '');
        dom.setAttribute('data-latex', latex);
        dom.innerHTML = renderKatexSafe(latex, false);
      };

      sync(currentNode);

      dom.addEventListener('click', (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        if (typeof getPos !== 'function') return;
        const pos = getPos();
        if (typeof pos !== 'number') return;
        const updated = window.prompt('Edit inline LaTeX:', String(currentNode.attrs.latex || ''));
        if (updated === null) return;
        const tr = editor.view.state.tr.setNodeMarkup(pos, undefined, { latex: updated });
        editor.view.dispatch(tr);
      });

      return {
        dom,
        update(updatedNode) {
          if (updatedNode.type !== currentNode.type) return false;
          currentNode = updatedNode;
          sync(currentNode);
          return true;
        },
        selectNode() {
          dom.classList.add('ProseMirror-selectednode');
        },
        deselectNode() {
          dom.classList.remove('ProseMirror-selectednode');
        },
        ignoreMutation() {
          return true;
        },
      };
    };
  },
});

export const MathBlock = Node.create({
  name: 'mathBlock',
  group: 'block',
  atom: true,
  selectable: true,

  addAttributes() {
    return {
      latex: {
        default: '',
        parseHTML: (el) => el.getAttribute('data-latex') || el.textContent || '',
        renderHTML: (attrs) => ({ 'data-latex': attrs.latex || '' }),
      },
    };
  },

  parseHTML() {
    return [{ tag: 'div[data-type="math-block"]' }];
  },

  renderHTML({ HTMLAttributes }) {
    return ['div', mergeAttributes(HTMLAttributes, { 'data-type': 'math-block', class: 'math-block' })];
  },

  addCommands() {
    return {
      setMathBlock:
        (latex: string) =>
        ({ commands }) => {
          return commands.insertContent({ type: this.name, attrs: { latex } });
        },
    };
  },

  addNodeView() {
    return ({ node, editor, getPos }) => {
      let currentNode = node;
      const dom = document.createElement('div');
      dom.className = 'math-block';
      dom.setAttribute('data-type', 'math-block');
      dom.title = 'Click to edit display LaTeX equation';
      dom.contentEditable = 'false';

      const sync = (n: typeof node) => {
        const latex = String(n.attrs.latex || '');
        dom.setAttribute('data-latex', latex);
        dom.innerHTML = renderKatexSafe(latex, true);
      };

      sync(currentNode);

      dom.addEventListener('click', (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        if (typeof getPos !== 'function') return;
        const pos = getPos();
        if (typeof pos !== 'number') return;
        const updated = window.prompt('Edit block LaTeX:', String(currentNode.attrs.latex || ''));
        if (updated === null) return;
        const tr = editor.view.state.tr.setNodeMarkup(pos, undefined, { latex: updated });
        editor.view.dispatch(tr);
      });

      return {
        dom,
        update(updatedNode) {
          if (updatedNode.type !== currentNode.type) return false;
          currentNode = updatedNode;
          sync(currentNode);
          return true;
        },
        selectNode() {
          dom.classList.add('ProseMirror-selectednode');
        },
        deselectNode() {
          dom.classList.remove('ProseMirror-selectednode');
        },
        ignoreMutation() {
          return true;
        },
      };
    };
  },
});

// ---------------------------------------------------------------------------
// 7. CommentMark + resolved state helper
// ---------------------------------------------------------------------------

let resolvedCommentIds = new Set<string>();

export function syncResolvedCommentDOM(): void {
  const anchors = document.querySelectorAll<HTMLElement>('.comment-anchor[data-comment-id]');
  anchors.forEach((el) => {
    const cid = el.getAttribute('data-comment-id') || '';
    if (cid && resolvedCommentIds.has(cid)) {
      el.classList.add('resolved');
    } else {
      el.classList.remove('resolved');
    }
  });
}

export function setResolvedComments(ids: string[]): void {
  resolvedCommentIds = new Set((ids || []).map((id) => String(id).trim()).filter(Boolean));
  syncResolvedCommentDOM();
}

export const CommentMark = Mark.create({
  name: 'comment',
  excludes: '',
  inclusive: false,

  addAttributes() {
    return {
      commentId: {
        default: '',
        parseHTML: (el) => el.getAttribute('data-comment-id') || '',
        renderHTML: (attrs) => ({ 'data-comment-id': attrs.commentId || '' }),
      },
    };
  },

  parseHTML() {
    return [{ tag: 'span.comment-anchor[data-comment-id]' }, { tag: 'span[data-comment-id]' }];
  },

  renderHTML({ HTMLAttributes }) {
    const cid = String(HTMLAttributes['data-comment-id'] || '');
    const cls = cid && resolvedCommentIds.has(cid) ? 'comment-anchor resolved' : 'comment-anchor';
    return ['span', mergeAttributes(HTMLAttributes, { class: cls }), 0];
  },

  addCommands() {
    return {
      setComment:
        (commentId: string) =>
        ({ commands }) => {
          return commands.setMark(this.name, { commentId });
        },
      unsetComment:
        (commentId: string) =>
        ({ state, tr, dispatch }) => {
          const markType = state.schema.marks[this.name];
          if (!markType) return false;
          let changed = false;
          state.doc.descendants((node, pos) => {
            if (!node.isText) return;
            for (const m of node.marks) {
              if (m.type === markType && (!commentId || m.attrs.commentId === commentId)) {
                tr.removeMark(pos, pos + node.nodeSize, m);
                changed = true;
              }
            }
          });
          if (changed && dispatch) dispatch(tr);
          return changed;
        },
    };
  },
});
