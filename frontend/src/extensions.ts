import { Extension, Mark, Node, mergeAttributes } from '@tiptap/core';
import Image from '@tiptap/extension-image';
import Paragraph from '@tiptap/extension-paragraph';
import Table, { TableView } from '@tiptap/extension-table';
import TableCell from '@tiptap/extension-table-cell';
import TableHeader from '@tiptap/extension-table-header';
import type { Node as PMNode } from '@tiptap/pm/model';
import { NodeSelection, Plugin, PluginKey } from '@tiptap/pm/state';
import type { EditorView } from '@tiptap/pm/view';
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
    customParagraph: {
      setParagraphIndents: (attrs: {
        leftIndent?: number;
        firstLineIndent?: number;
        tabStops?: number[];
      }) => ReturnType;
    };
    customTable: {
      setTableStyle: (tableStyle: string) => ReturnType;
    };
    pageBreak: {
      setPageBreak: (orientation?: string | null) => ReturnType;
    };
    sectionBreak: {
      setSectionBreak: (orientation?: 'portrait' | 'landscape', columns?: number) => ReturnType;
    };
    caption: {
      insertCaption: (label?: 'Figure' | 'Table' | 'Equation', text?: string) => ReturnType;
    };
    crossRef: {
      insertCrossRef: (targetId: string, label?: string, display?: string) => ReturnType;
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

function _parsePxAttr(raw: string | null | undefined): number {
  if (!raw) return 0;
  const s = String(raw).trim();
  if (!s) return 0;
  const n = parseFloat(s);
  if (!Number.isFinite(n)) return 0;
  if (s.endsWith('pt')) return Math.round((n * 96) / 72);
  if (s.endsWith('in')) return Math.round(n * 96);
  return Math.round(n);
}

function _parseTabStopsAttr(el: HTMLElement): number[] {
  const raw = el.getAttribute('data-tab-stops');
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.map((n) => Math.round(Number(n))).filter((n) => Number.isFinite(n) && n >= 0);
  } catch {
    return [];
  }
}

export const CustomParagraph = Paragraph.extend({
  addAttributes() {
    return {
      ...this.parent?.(),
      leftIndent: {
        default: 0,
        parseHTML: (el) => Math.max(0, _parsePxAttr(el.style.marginLeft)),
        renderHTML: (attrs) => {
          const v = Number(attrs.leftIndent) || 0;
          return v > 0 ? { style: `margin-left: ${v}px` } : {};
        },
      },
      firstLineIndent: {
        default: 0,
        parseHTML: (el) => _parsePxAttr(el.style.textIndent),
        renderHTML: (attrs) => {
          const v = Number(attrs.firstLineIndent) || 0;
          return v !== 0 ? { style: `text-indent: ${v}px` } : {};
        },
      },
      tabStops: {
        default: [],
        parseHTML: (el) => _parseTabStopsAttr(el),
        renderHTML: (attrs) => {
          const stops = Array.isArray(attrs.tabStops) ? attrs.tabStops : [];
          return stops.length > 0 ? { 'data-tab-stops': JSON.stringify(stops) } : {};
        },
      },
    };
  },

  addCommands() {
    return {
      ...this.parent?.(),
      setParagraphIndents:
        (attrs: { leftIndent?: number; firstLineIndent?: number; tabStops?: number[] }) =>
        ({ commands }) => {
          const patch: Record<string, unknown> = {};
          if (attrs.leftIndent !== undefined) {
            patch.leftIndent = Math.max(0, Math.round(Number(attrs.leftIndent) || 0));
          }
          if (attrs.firstLineIndent !== undefined) {
            patch.firstLineIndent = Math.round(Number(attrs.firstLineIndent) || 0);
          }
          if (attrs.tabStops !== undefined) {
            patch.tabStops = Array.isArray(attrs.tabStops)
              ? attrs.tabStops
                  .map((n) => Math.round(Number(n)))
                  .filter((n) => Number.isFinite(n) && n >= 0)
                  .sort((a, b) => a - b)
              : [];
          }
          if (Object.keys(patch).length === 0) return false;
          let applied = false;
          for (const t of ['paragraph', 'heading']) {
            if (commands.updateAttributes(t, patch)) {
              applied = true;
            }
          }
          return applied;
        },
    };
  },
});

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
            parseHTML: () => null,
            renderHTML: () => ({}),
          },
        },
      },
      {
        types: ['heading'],
        attributes: {
          leftIndent: {
            default: 0,
            parseHTML: (el) => _parsePxAttr(el.style.marginLeft),
            renderHTML: (attrs) => {
              const v = Number(attrs.leftIndent) || 0;
              return v > 0 ? { style: `margin-left: ${v}px` } : {};
            },
          },
          firstLineIndent: {
            default: 0,
            parseHTML: (el) => _parsePxAttr(el.style.textIndent),
            renderHTML: (attrs) => {
              const v = Number(attrs.firstLineIndent) || 0;
              return v !== 0 ? { style: `text-indent: ${v}px` } : {};
            },
          },
          tabStops: {
            default: [],
            parseHTML: (el) => _parseTabStopsAttr(el),
            renderHTML: (attrs) => {
              const stops = Array.isArray(attrs.tabStops) ? attrs.tabStops : [];
              return stops.length > 0 ? { 'data-tab-stops': JSON.stringify(stops) } : {};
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

function _isLightBackground(raw: unknown): boolean {
  const s = String(raw || '').trim().toLowerCase();
  if (!s) return false;
  let r = 0;
  let g = 0;
  let b = 0;
  if (s.startsWith('#')) {
    let hex = s.slice(1);
    if (hex.length === 3) hex = hex.split('').map((c) => c + c).join('');
    if (hex.length !== 6) return false;
    r = parseInt(hex.slice(0, 2), 16);
    g = parseInt(hex.slice(2, 4), 16);
    b = parseInt(hex.slice(4, 6), 16);
  } else {
    const m = s.match(/rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/);
    if (!m) return false;
    r = Number(m[1]);
    g = Number(m[2]);
    b = Number(m[3]);
  }
  return 0.299 * r + 0.587 * g + 0.114 * b > 150;
}

export const CustomTableCell = TableCell.extend({
  addAttributes() {
    return {
      ...this.parent?.(),
      backgroundColor: {
        default: null,
        parseHTML: (element) => element.style.backgroundColor || element.getAttribute('data-background-color') || null,
        renderHTML: (attributes) => {
          if (!attributes.backgroundColor) return {};
          const attrs: Record<string, string> = { style: `background-color: ${attributes.backgroundColor}` };
          if (_isLightBackground(attributes.backgroundColor)) {
            attrs['data-bg-luma'] = 'light';
          }
          return attrs;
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
          const attrs: Record<string, string> = { style: `background-color: ${attributes.backgroundColor}` };
          if (_isLightBackground(attributes.backgroundColor)) {
            attrs['data-bg-luma'] = 'light';
          }
          return attrs;
        },
      },
    };
  },
});

// ---------------------------------------------------------------------------
// 4. ResizableImage (block image with 6-handle zoom-safe resize, wrap, drag-move, paste/drop)
// ---------------------------------------------------------------------------

type ResizeHandleKind = 'nw' | 'ne' | 'sw' | 'se' | 'w' | 'e';

const RESIZE_HANDLES: ReadonlyArray<{ kind: ResizeHandleKind; title: string }> = [
  { kind: 'nw', title: 'Drag corner to resize (Shift for freeform)' },
  { kind: 'ne', title: 'Drag corner to resize (Shift for freeform)' },
  { kind: 'sw', title: 'Drag corner to resize (Shift for freeform)' },
  { kind: 'se', title: 'Drag corner to resize (Shift for freeform)' },
  { kind: 'w', title: 'Drag edge to resize (Shift for width only)' },
  { kind: 'e', title: 'Drag edge to resize (Shift for width only)' },
];

const imagePasteDropPluginKey = new PluginKey('resizableImagePasteDrop');

function extractImageFiles(list: FileList | DataTransferItemList | null | undefined): File[] {
  const out: File[] = [];
  if (!list) return out;
  for (let i = 0; i < list.length; i += 1) {
    const entry = list[i] as File | DataTransferItem;
    if ('kind' in entry) {
      if (entry.kind === 'file' && entry.type.startsWith('image/')) {
        const f = entry.getAsFile();
        if (f) out.push(f);
      }
    } else if (entry instanceof File && entry.type.startsWith('image/')) {
      out.push(entry);
    }
  }
  return out;
}

function insertImageFileIntoView(view: EditorView, file: File, dropPos?: number | null): void {
  const imageType = view.state.schema.nodes.image;
  if (!imageType) return;
  const reader = new FileReader();
  reader.onload = () => {
    const src = typeof reader.result === 'string' ? reader.result : '';
    if (!src || view.isDestroyed) return;
    const node = imageType.create({
      src,
      alt: file.name || 'Pasted image',
      align: 'center',
      wrap: 'block',
    });
    let tr = view.state.tr;
    let targetPos: number;
    if (typeof dropPos === 'number') {
      targetPos = Math.max(0, Math.min(tr.doc.content.size, dropPos));
      tr = tr.insert(targetPos, node);
    } else {
      targetPos = tr.selection.from;
      tr = tr.replaceSelectionWith(node, false);
    }
    try {
      const approxPos = Math.max(0, Math.min(tr.doc.content.size - 1, targetPos));
      const maybeNode = tr.doc.nodeAt(approxPos);
      if (maybeNode && maybeNode.type === imageType) {
        tr = tr.setSelection(NodeSelection.create(tr.doc, approxPos));
      } else if (approxPos > 0) {
        const beforeNode = tr.doc.nodeAt(approxPos - 1);
        if (beforeNode && beforeNode.type === imageType) {
          tr = tr.setSelection(NodeSelection.create(tr.doc, approxPos - 1));
        }
      }
    } catch {
      // Fall back to ProseMirror default selection if resolved node differs.
    }
    view.dispatch(tr);
    view.focus();
  };
  reader.readAsDataURL(file);
}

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

  addProseMirrorPlugins() {
    return [
      ...(this.parent?.() ?? []),
      new Plugin({
        key: imagePasteDropPluginKey,
        props: {
          handlePaste(view, event) {
            const cb = event.clipboardData;
            if (!cb) return false;
            let imageFiles = extractImageFiles(cb.items);
            if (imageFiles.length === 0) {
              imageFiles = extractImageFiles(cb.files);
            }
            if (imageFiles.length === 0) return false;

            const plain = (cb.getData('text/plain') || '').trim();
            const html = cb.getData('text/html') || '';
            const htmlText = html
              .replace(/<img\b[^>]*>/gi, '')
              .replace(/<[^>]+>/g, '')
              .trim();
            if (plain || htmlText) {
              // Mixed text + image clipboard payload: allow normal rich paste.
              return false;
            }

            event.preventDefault();
            for (const file of imageFiles) {
              insertImageFileIntoView(view, file);
            }
            return true;
          },
          handleDrop(view, event, _slice, moved) {
            if (moved) return false;
            const dt = event.dataTransfer;
            if (!dt || !dt.files || dt.files.length === 0) return false;
            const imageFiles = extractImageFiles(dt.files);
            if (imageFiles.length === 0) return false;

            event.preventDefault();
            const coords = view.posAtCoords({ left: event.clientX, top: event.clientY });
            const dropPos = coords ? coords.pos : view.state.selection.to;
            for (const file of imageFiles) {
              insertImageFileIntoView(view, file, dropPos);
            }
            return true;
          },
        },
      }),
    ];
  },

  addNodeView() {
    return ({ node, editor, getPos }) => {
      let currentNode = node;

      const wrapper = document.createElement('figure');
      wrapper.className = 'resizable-image-wrapper';
      wrapper.draggable = true;

      const box = document.createElement('div');
      box.className = 'resizable-image-box';

      const img = document.createElement('img');
      img.draggable = false;

      const dragGrip = document.createElement('span');
      dragGrip.className = 'image-drag-grip';
      dragGrip.textContent = '⋮⋮ Move';
      dragGrip.title = 'Drag image to move anywhere in document';

      const sizeBadge = document.createElement('span');
      sizeBadge.className = 'image-size-badge';
      sizeBadge.hidden = true;

      box.appendChild(img);
      box.appendChild(dragGrip);
      box.appendChild(sizeBadge);

      const handleEls: HTMLDivElement[] = [];
      for (const spec of RESIZE_HANDLES) {
        const handle = document.createElement('div');
        handle.className = 'resize-handle';
        handle.setAttribute('data-handle', spec.kind);
        handle.title = spec.title;
        handle.draggable = false;
        box.appendChild(handle);
        handleEls.push(handle);
      }

      const captionEl = document.createElement('figcaption');
      captionEl.className = 'resizable-image-caption';
      captionEl.title = 'Double-click to edit caption';

      wrapper.appendChild(box);
      wrapper.appendChild(captionEl);

      const syncAttrs = (n: typeof node) => {
        const a = n.attrs;
        img.src = a.src || '';
        img.alt = a.alt || '';
        if (a.title) img.title = a.title;
        else img.removeAttribute('title');

        if (a.width && a.height) {
          img.style.width = `${a.width}px`;
          img.style.height = `${a.height}px`;
        } else if (a.width) {
          img.style.width = `${a.width}px`;
          img.style.height = 'auto';
        } else if (a.height) {
          img.style.width = 'auto';
          img.style.height = `${a.height}px`;
        } else {
          img.style.width = '';
          img.style.height = '';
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

      // Select image cleanly on click without preventing HTML5 dragstart
      wrapper.addEventListener('mousedown', (ev: MouseEvent) => {
        const target = ev.target as HTMLElement | null;
        if (target?.closest?.('.resize-handle')) return;
        if (typeof getPos !== 'function') return;
        const pos = getPos();
        if (typeof pos !== 'number') return;
        const { selection, doc } = editor.view.state;
        const alreadySelected =
          selection instanceof NodeSelection && selection.from === pos;
        if (!alreadySelected) {
          const tr = editor.view.state.tr.setSelection(NodeSelection.create(doc, pos));
          editor.view.dispatch(tr);
        }
      });

      wrapper.addEventListener('dragstart', (ev: DragEvent) => {
        const target = ev.target as HTMLElement | null;
        if (target?.closest?.('.resize-handle')) {
          ev.preventDefault();
          return;
        }
        if (typeof getPos === 'function') {
          const pos = getPos();
          if (typeof pos === 'number') {
            const { selection, doc } = editor.view.state;
            if (!(selection instanceof NodeSelection && selection.from === pos)) {
              editor.view.dispatch(
                editor.view.state.tr.setSelection(NodeSelection.create(doc, pos))
              );
            }
          }
        }
      });

      captionEl.addEventListener('dblclick', (ev: MouseEvent) => {
        ev.preventDefault();
        ev.stopPropagation();
        window.dispatchEvent(new CustomEvent('editor:image-edit-caption'));
      });

      let dragging = false;
      let activeHandleKind: ResizeHandleKind = 'se';
      let activeHandleEl: HTMLElement | null = null;
      let activePointerId: number | null = null;
      let startX = 0;
      let startY = 0;
      let startW = 0;
      let startH = 0;
      let scaleFactor = 1;
      let maxContentW = 900;
      let aspectRatio = 1;
      let latestW = 0;
      let latestH = 0;

      const clamp = (val: number, minV: number, maxV: number) =>
        Math.max(minV, Math.min(maxV, val));

      const cleanupPointerListeners = () => {
        window.removeEventListener('pointermove', onPointerMove);
        window.removeEventListener('pointerup', onPointerEnd);
        window.removeEventListener('pointercancel', onPointerEnd);
      };

      const onPointerMove = (ev: PointerEvent) => {
        if (!dragging) return;
        const dx = (ev.clientX - startX) / (scaleFactor || 1);
        const dy = (ev.clientY - startY) / (scaleFactor || 1);
        const signX = activeHandleKind.includes('w') ? -1 : 1;
        const signY = activeHandleKind.includes('n') ? -1 : 1;
        const isSideOnly = activeHandleKind === 'w' || activeHandleKind === 'e';

        if (ev.shiftKey) {
          latestW = clamp(Math.round(startW + signX * dx), 32, maxContentW);
          latestH = isSideOnly
            ? startH
            : clamp(Math.round(startH + signY * dy), 24, 1400);
          sizeBadge.textContent = `${latestW} × ${latestH} px (Free)`;
        } else {
          latestW = clamp(Math.round(startW + signX * dx), 32, maxContentW);
          latestH = clamp(Math.round(latestW / Math.max(0.05, aspectRatio)), 24, 1400);
          sizeBadge.textContent = `${latestW} × ${latestH} px`;
        }

        img.style.width = `${latestW}px`;
        img.style.height = `${latestH}px`;
      };

      const onPointerEnd = () => {
        if (!dragging) return;
        dragging = false;
        wrapper.classList.remove('resizing');
        sizeBadge.hidden = true;
        if (activeHandleEl && activePointerId !== null) {
          try {
            activeHandleEl.releasePointerCapture(activePointerId);
          } catch {
            // Ignore if pointer capture already ended.
          }
        }
        activeHandleEl = null;
        activePointerId = null;
        cleanupPointerListeners();

        if (typeof getPos === 'function') {
          const pos = getPos();
          if (typeof pos === 'number') {
            let tr = editor.view.state.tr.setNodeMarkup(pos, undefined, {
              ...currentNode.attrs,
              width: latestW,
              height: latestH,
            });
            try {
              tr = tr.setSelection(NodeSelection.create(tr.doc, pos));
            } catch {
              // Keep existing selection if node moved.
            }
            editor.view.dispatch(tr);
          }
        }
      };

      for (const hEl of handleEls) {
        hEl.addEventListener('pointerdown', (ev: PointerEvent) => {
          ev.preventDefault();
          ev.stopPropagation();

          const rect = img.getBoundingClientRect();
          const layoutW = img.offsetWidth || rect.width || 240;
          scaleFactor = layoutW > 0 && rect.width > 0 ? rect.width / layoutW : 1;

          const editorStyle = window.getComputedStyle(editor.view.dom);
          const padL = parseFloat(editorStyle.paddingLeft || '0') || 0;
          const padR = parseFloat(editorStyle.paddingRight || '0') || 0;
          const domInnerW = Math.round(editor.view.dom.clientWidth - padL - padR);
          maxContentW = Math.max(200, domInnerW > 120 ? domInnerW : 900);

          const measuredW = Math.round(img.offsetWidth || rect.width / scaleFactor || 240);
          const measuredH = Math.round(img.offsetHeight || rect.height / scaleFactor || 160);
          startW = clamp(currentNode.attrs.width || measuredW, 32, maxContentW);
          startH = Math.max(24, currentNode.attrs.height || measuredH);

          if (img.naturalWidth > 0 && img.naturalHeight > 0 && !ev.shiftKey && !currentNode.attrs.height) {
            aspectRatio = img.naturalWidth / img.naturalHeight;
          } else {
            aspectRatio = startW / Math.max(1, startH);
          }

          activeHandleKind = (hEl.getAttribute('data-handle') as ResizeHandleKind) || 'se';
          activeHandleEl = hEl;
          activePointerId = ev.pointerId;
          try {
            hEl.setPointerCapture(ev.pointerId);
          } catch {
            // Optional in synthetic test events.
          }

          startX = ev.clientX;
          startY = ev.clientY;
          latestW = startW;
          latestH = startH;
          dragging = true;
          wrapper.classList.add('resizing');
          sizeBadge.textContent = `${latestW} × ${latestH} px`;
          sizeBadge.hidden = false;

          window.addEventListener('pointermove', onPointerMove);
          window.addEventListener('pointerup', onPointerEnd);
          window.addEventListener('pointercancel', onPointerEnd);
        });
      }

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
        stopEvent(ev: Event) {
          const target = ev.target as HTMLElement | null;
          if (target?.closest?.('.resize-handle')) return true;
          return false;
        },
        destroy() {
          cleanupPointerListeners();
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
      columns: {
        default: 1,
        parseHTML: (el) => {
          const n = parseInt(el.getAttribute('data-columns') || '1', 10);
          return n === 2 || n === 3 ? n : 1;
        },
        renderHTML: (attrs) => {
          const n = Number(attrs.columns);
          const cols = n === 2 || n === 3 ? n : 1;
          return { 'data-columns': String(cols) };
        },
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
        (orientation: 'portrait' | 'landscape' = 'landscape', columns = 1) =>
        ({ commands }) => {
          const cols = columns === 2 || columns === 3 ? columns : 1;
          return commands.insertContent({
            type: this.name,
            attrs: {
              orientation: orientation === 'portrait' ? 'portrait' : 'landscape',
              columns: cols,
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
      label.className = 'page-break-label section-break-label';
      label.textContent = 'Section Break — Landscape';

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
        const cols = n.attrs.columns === 2 || n.attrs.columns === 3 ? Number(n.attrs.columns) : 1;
        const breakType = String(n.attrs.breakType || 'nextPage');
        dom.setAttribute('data-orientation', ori);
        dom.setAttribute('data-columns', String(cols));
        dom.setAttribute('data-break-type', breakType);
        const oriTitle = ori === 'landscape' ? 'Landscape' : 'Portrait';
        const colSuffix = cols > 1 ? ` · ${cols} Columns` : '';
        label.textContent = `Section Break — ${oriTitle}${colSuffix}`;
        pill.textContent = oriTitle;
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

// ---------------------------------------------------------------------------
// 8. Caption, CrossRef & CaptionNumberingExtension
// ---------------------------------------------------------------------------

type CaptionLabel = 'Figure' | 'Table' | 'Equation';

function normalizeCaptionLabel(raw: unknown): CaptionLabel {
  const s = String(raw || '').trim().toLowerCase();
  if (s === 'table') return 'Table';
  if (s === 'equation') return 'Equation';
  return 'Figure';
}

let _captionSeq = 1;
function nextCaptionId(): string {
  const id = `cap-${Date.now().toString(36)}-${_captionSeq}`;
  _captionSeq += 1;
  return id;
}

export const Caption = Node.create({
  name: 'caption',
  group: 'block',
  content: 'inline*',

  addAttributes() {
    return {
      label: {
        default: 'Figure',
        parseHTML: (el) => normalizeCaptionLabel(el.getAttribute('data-caption-label')),
        renderHTML: () => ({}),
      },
      captionId: {
        default: '',
        parseHTML: (el) => el.getAttribute('data-caption-id') || '',
        renderHTML: () => ({}),
      },
      number: {
        default: 1,
        parseHTML: (el) => {
          const n = parseInt(el.getAttribute('data-caption-number') || '1', 10);
          return Number.isFinite(n) && n > 0 ? n : 1;
        },
        renderHTML: () => ({}),
      },
    };
  },

  parseHTML() {
    return [{ tag: 'p.doc-caption' }, { tag: 'p[data-caption-id]' }];
  },

  renderHTML({ node, HTMLAttributes }) {
    const label = normalizeCaptionLabel(node.attrs.label);
    const num = Number(node.attrs.number) || 1;
    const cid = String(node.attrs.captionId || '');
    return [
      'p',
      mergeAttributes(HTMLAttributes, {
        class: 'doc-caption',
        'data-caption-id': cid,
        'data-caption-label': label,
        'data-caption-number': String(num),
        'data-caption-prefix': `${label} ${num}: `,
      }),
      0,
    ];
  },

  addKeyboardShortcuts() {
    return {
      Enter: () => {
        if (!this.editor.isActive(this.name)) return false;
        return this.editor.chain().splitBlock().setNode('paragraph').run();
      },
    };
  },

  addCommands() {
    return {
      insertCaption:
        (label: CaptionLabel = 'Figure', text = '') =>
        ({ commands }) => {
          const normLabel = normalizeCaptionLabel(label);
          const cid = nextCaptionId();
          const cleanText = String(text || '');
          return commands.insertContent({
            type: this.name,
            attrs: {
              label: normLabel,
              captionId: cid,
              number: 1,
            },
            content: cleanText ? [{ type: 'text', text: cleanText }] : [],
          });
        },
    };
  },
});

export const CrossRef = Node.create({
  name: 'crossRef',
  inline: true,
  group: 'inline',
  atom: true,
  selectable: true,

  addAttributes() {
    return {
      targetId: {
        default: '',
        parseHTML: (el) => el.getAttribute('data-ref-target') || '',
        renderHTML: (attrs) => ({ 'data-ref-target': String(attrs.targetId || '') }),
      },
      label: {
        default: 'Figure',
        parseHTML: (el) => normalizeCaptionLabel(el.getAttribute('data-ref-label')),
        renderHTML: (attrs) => ({ 'data-ref-label': normalizeCaptionLabel(attrs.label) }),
      },
      display: {
        default: '[Ref]',
        parseHTML: (el) => el.textContent || '[Ref]',
        renderHTML: () => ({}),
      },
    };
  },

  parseHTML() {
    return [{ tag: 'span.doc-cross-ref' }, { tag: 'span[data-ref-target]' }];
  },

  renderHTML({ node, HTMLAttributes }) {
    return [
      'span',
      mergeAttributes(HTMLAttributes, {
        class: 'doc-cross-ref',
        'data-ref-target': String(node.attrs.targetId || ''),
        contenteditable: 'false',
      }),
      String(node.attrs.display || '[Ref]'),
    ];
  },

  addCommands() {
    return {
      insertCrossRef:
        (targetId: string, label = 'Figure', display = '') =>
        ({ state, commands }) => {
          const tid = String(targetId || '').trim();
          if (!tid) return false;
          let resolvedLabel = normalizeCaptionLabel(label);
          let resolvedDisplay = String(display || '').trim();
          if (!resolvedDisplay) {
            state.doc.descendants((node) => {
              if (node.type.name === 'caption' && String(node.attrs.captionId || '') === tid) {
                resolvedLabel = normalizeCaptionLabel(node.attrs.label);
                resolvedDisplay = `${resolvedLabel} ${Number(node.attrs.number) || 1}`;
                return false;
              }
              return true;
            });
          }
          return commands.insertContent({
            type: this.name,
            attrs: {
              targetId: tid,
              label: resolvedLabel,
              display: resolvedDisplay || '[Broken Ref]',
            },
          });
        },
    };
  },

  addNodeView() {
    return ({ node }) => {
      let currentNode = node;
      const dom = document.createElement('span');
      dom.className = 'doc-cross-ref';
      dom.contentEditable = 'false';

      const sync = (n: PMNode) => {
        const tid = String(n.attrs.targetId || '');
        const lbl = normalizeCaptionLabel(n.attrs.label);
        const disp = String(n.attrs.display || '[Ref]');
        dom.setAttribute('data-ref-target', tid);
        dom.setAttribute('data-ref-label', lbl);
        dom.textContent = disp;
        dom.title = `Jump to ${disp}`;
      };

      sync(currentNode);

      dom.addEventListener('click', (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        const tid = String(currentNode.attrs.targetId || '');
        if (!tid) return;
        const targetEl = document.querySelector<HTMLElement>(
          `.doc-caption[data-caption-id="${CSS.escape(tid)}"]`
        );
        if (targetEl) {
          targetEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
          targetEl.classList.add('caption-flash');
          window.setTimeout(() => targetEl.classList.remove('caption-flash'), 1200);
        }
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

const captionNumberingPluginKey = new PluginKey('captionNumbering');

export const CaptionNumberingExtension = Extension.create({
  name: 'captionNumbering',

  addProseMirrorPlugins() {
    return [
      new Plugin({
        key: captionNumberingPluginKey,
        appendTransaction(transactions, _oldState, newState) {
          if (!transactions.some((tr) => tr.docChanged)) return null;

          const counts: Record<string, number> = {};
          const captionMap = new Map<string, { label: CaptionLabel; number: number }>();
          const updates: Array<{ pos: number; attrs: Record<string, unknown> }> = [];

          newState.doc.descendants((node, pos) => {
            if (node.type.name === 'caption') {
              const label = normalizeCaptionLabel(node.attrs.label);
              const nextNum = (counts[label] || 0) + 1;
              counts[label] = nextNum;
              let cid = String(node.attrs.captionId || '').trim() || `cap-${pos}`;
              if (captionMap.has(cid)) {
                cid = nextCaptionId();
              }
              captionMap.set(cid, { label, number: nextNum });

              if (
                node.attrs.number !== nextNum ||
                node.attrs.label !== label ||
                node.attrs.captionId !== cid
              ) {
                updates.push({
                  pos,
                  attrs: {
                    ...node.attrs,
                    label,
                    captionId: cid,
                    number: nextNum,
                  },
                });
              }
            }
          });

          newState.doc.descendants((node, pos) => {
            if (node.type.name === 'crossRef') {
              const tid = String(node.attrs.targetId || '');
              const target = tid ? captionMap.get(tid) : undefined;
              const expectedDisplay = target ? `${target.label} ${target.number}` : '[Broken Ref]';
              const expectedLabel = target ? target.label : normalizeCaptionLabel(node.attrs.label);

              if (node.attrs.display !== expectedDisplay || node.attrs.label !== expectedLabel) {
                updates.push({
                  pos,
                  attrs: {
                    ...node.attrs,
                    label: expectedLabel,
                    display: expectedDisplay,
                  },
                });
              }
            }
          });

          if (updates.length === 0) return null;

          const tr = newState.tr;
          for (const u of updates) {
            tr.setNodeMarkup(u.pos, undefined, u.attrs);
          }
          tr.setMeta('addToHistory', false);
          return tr;
        },
      }),
    ];
  },
});
