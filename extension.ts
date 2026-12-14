import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import type { ExtensionAPI, ExtensionContext, ExtensionUIContext, Theme } from "@earendil-works/pi-coding-agent";
import { getAgentDir, getMarkdownTheme, SettingsManager } from "@earendil-works/pi-coding-agent";
import {
  Container,
  Markdown,
  Spacer,
  visibleWidth,
  type Component,
  type TUI,
  type TuiMouseEvent,
} from "@earendil-works/pi-tui";

const TYPE = "reply-annotations";
const GUIDE_TYPE = "pi-infer-questions-guide";
const GUIDE = [
  'When you need a decision or input from the user, ask it as a question that ends with "?", at the end of your reply.',
  "Put one question in one sentence or one list item.",
  'For a choice, name the alternatives in the question ("Should I A, B, or C?") or list them as items directly under the question.',
  'For a proposal, ask for the go-ahead ("Should I do X?"). Do not only write "I recommend X".',
  "Do not ask questions in text that comes before a tool call. Ask only when you stop.",
];
const BUTTON_MOTION = "\x1b[?1000h\x1b[?1002h\x1b[?1004h\x1b[?1006h";
const ANY_MOTION = "\x1b[?1003h";
const OPEN = "\uE010";
const CLOSE = "\uE011";
const plain = (text: string) => text.replace(/[`*]|__|~~/g, "");
const TOKEN = /[\uE010\uE011]|\x1b\[[0-9;]*m|\x1b\]8;[^\x07\x1b]*(?:\x07|\x1b\\)|[^]/gu;
const SGR_RESET = /^\x1b\[(?:0|22|24|27|39)?m$/;

interface Analysis {
  range: [number, number];
  kind: "choice" | "yes_no" | "open";
  options: [number, number][];
}
interface Data {
  reply: { at: number; block: number; length: number };
  annotations: (Analysis & { type: "question" })[];
}

type Native = { start(models: string): void; questions(markdown: string): Promise<string> };
let loaded: { native: Native } | { error: string } | undefined;
function loadNative(): { native: Native } | { error: string } {
  const platform = `${process.platform}-${process.arch}`;
  if (!["darwin-arm64", "linux-arm64", "linux-x64"].includes(platform)) return { error: `${platform} is not supported` };
  const name = `@andreypopp/pi-infer-questions-${platform}`;
  const require = createRequire(import.meta.url);
  let root: string;
  try {
    root = dirname(require.resolve(`${name}/package.json`));
  } catch {
    return { error: `the package ${name} is not installed; install with optional dependencies enabled` };
  }
  try {
    const addon = require(join(root, "questions.node"));
    addon.start(join(root, "models"));
    return { native: addon as Native };
  } catch (error) {
    return { error: `the module or the models in ${root} do not load: ${error instanceof Error ? error.message : error}` };
  }
}

let hovered: string | undefined;
let moves = 0;
let lastHoverMove = 0;
let tui: TUI | undefined;
let editor: Pick<ExtensionUIContext, "getEditorText" | "setEditorText"> | undefined;
const patched = new WeakSet<TUI>();
const collapsed = new WeakSet<Component>();
const pending = new Map<string, Component>();

const parentOf = (node: Component, child: Component): Container | undefined => {
  const children = (node as Container).children ?? [];
  if (children.includes(child)) return node as Container;
  for (const next of children) {
    const found = parentOf(next, child);
    if (found) return found;
  }
  return undefined;
};

// pi still draws a spacer line for the assistant message whose text the transformer hides (after its
// thinking block, if any), and the custom entry adds its own spacer, so the reply would move down one row
// when its entry replaces it. The removed lines can carry pi's OSC 133 zone markers, so they are kept.
const collapseHidden = (root: Component): boolean => {
  const entry = tui && parentOf(tui, root);
  const chat = entry && tui && parentOf(tui, entry);
  if (!chat) return false;
  const hidden = chat.children[chat.children.indexOf(entry) - 1];
  if (!hidden || collapsed.has(hidden)) return true;
  collapsed.add(hidden);
  const render = hidden.render.bind(hidden);
  hidden.render = (width) => {
    const lines = [...render(width)];
    let tail = "";
    while (lines.length && visibleWidth(lines[lines.length - 1]!) === 0) tail = lines.pop() + tail;
    if (!lines.length) return [];
    lines[lines.length - 1] += tail;
    return lines;
  };
  return true;
};

const blocks = (cps: string[]): [number, number][] => {
  const found: [number, number][] = [];
  let begin = -1;
  let end = 0;
  let fenced = false;
  for (let start = 0; start <= cps.length; ) {
    const newline = cps.indexOf("\n", start);
    const stop = newline < 0 ? cps.length : newline;
    const line = cps.slice(start, stop).join("");
    if (/^\s*(```|~~~)/.test(line)) fenced = !fenced;
    if (!line.trim() && !fenced) {
      if (begin >= 0) found.push([begin, end]);
      begin = -1;
    } else {
      if (begin < 0) begin = start;
      end = stop;
    }
    start = stop + 1;
  }
  if (begin >= 0) found.push([begin, end]);
  return found;
};

interface Reply {
  quote: string;
  answer: string;
  overwrite?: boolean;
}
interface Cell {
  row: number;
  from: number;
  to: number;
  id: string;
  reply?: Reply;
}

class Interactive implements Component {
  private cells: Cell[] = [];
  private last?: { lines: readonly string[]; hover?: string; out: string[] };

  constructor(
    private readonly inner: Component,
    private readonly theme: Theme,
    private readonly id: string,
    private readonly replies: Reply[],
    private readonly send: (reply: Reply) => void,
  ) {}

  render(width: number): string[] {
    const lines = this.inner.render(width);
    const hover = hovered?.startsWith(`${this.id}:`) ? hovered : undefined;
    if (this.last?.lines === lines && this.last.hover === hover) return this.last.out;
    const [open, close] = this.theme.fg("accent", "\0").split("\0");
    this.cells = [];
    let option = -1;
    let seen = -1;
    let lit = false;
    const optionOn = () => `${open}${lit ? "\x1b[4;7m" : "\x1b[4m"}`;
    const optionOff = () => `${lit ? "\x1b[24;27m" : "\x1b[24m"}${close}`;
    const reapply = () => (option >= 0 ? optionOn() : "");
    const rendered = lines.map((line, row) => {
      let out = reapply();
      let column = 0;
      let cell: Cell | undefined;
      const begin = () => {
        const id = `${this.id}:${option}`;
        cell = { row, from: column, to: column, id, reply: this.replies[option] };
        this.cells.push(cell);
      };
      if (option >= 0) begin();
      for (const [token] of line.matchAll(TOKEN)) {
        if (token === OPEN) {
          option = ++seen;
          lit = `${this.id}:${option}` === hover;
          out += optionOn();
          begin();
        } else if (token === CLOSE) {
          out += optionOff();
          option = -1;
          cell = undefined;
        } else if (token.startsWith("\x1b")) {
          out += token + (SGR_RESET.test(token) ? reapply() : "");
        } else {
          out += token;
          column += visibleWidth(token);
          if (cell) cell.to = column;
        }
      }
      return out + (option >= 0 ? optionOff() : "");
    });
    this.last = { lines, hover, out: rendered };
    return rendered;
  }

  handleMouse(event: TuiMouseEvent) {
    const cell = this.cells.find((c) => c.row === event.y && event.x >= c.from && event.x < c.to);
    if (event.type === "click" && cell) {
      if (cell.reply) this.send(cell.reply);
      return { handled: true };
    }
    if (event.type !== "move" || !cell) return undefined;
    lastHoverMove = moves;
    if (hovered === cell.id) return { handled: true };
    hovered = cell.id;
    return { handled: true, render: true };
  }

  invalidate(): void {
    this.last = undefined;
    this.inner.invalidate();
  }
}

function validQuestions(data: Data, markdown: string): Analysis[] {
  const cps = Array.from(markdown);
  const range = (value: unknown, from = 0, to = cps.length): value is [number, number] =>
    Array.isArray(value) && value.length === 2 && value.every(Number.isInteger) && value[0] >= from && value[0] < value[1] && value[1] <= to;
  if (!Array.isArray(data.annotations)) return [];
  const disjoint = <T,>(items: T[], span: (item: T) => [number, number]): T[] => {
    let end = 0;
    return items.sort((a, b) => span(a)[0] - span(b)[0]).filter((item) => {
      const [start, stop] = span(item);
      if (start < end) return false;
      end = stop;
      return true;
    });
  };
  return disjoint(data.annotations.flatMap((annotation) => {
    if (!annotation || annotation.type !== "question" || !["choice", "yes_no", "open"].includes(annotation.kind) || !range(annotation.range) || !Array.isArray(annotation.options)) return [];
    return [{ ...annotation, options: annotation.kind === "choice" ? disjoint(annotation.options.filter((option) => range(option, ...annotation.range)), (option) => option) : [] }];
  }), (annotation) => annotation.range);
}

export default function (pi: ExtensionAPI) {
  const texts = new Set<string>();
  const replies = new Map<number, (string | undefined)[]>();
  let generation = 0;
  let failed = false;
  let context: ExtensionContext;
  const analysed = new Set<string>();
  const newest = new Map<string, string>();
  const key = (reply: Data["reply"]) => `${reply.at}:${reply.block}`;
  const markdownFor = ({ reply }: Data) => {
    if (!reply || !Number.isFinite(reply.at) || !Number.isInteger(reply.block) || reply.block < 0 || !Number.isInteger(reply.length)) return undefined;
    const markdown = replies.get(reply.at)?.[reply.block];
    return markdown !== undefined && Array.from(markdown).length === reply.length ? markdown : undefined;
  };

  pi.registerFlag("no-question-guide", {
    description: "Do not add the question-asking guideline to the system prompt",
    type: "boolean",
    default: false,
  });

  pi.on("before_agent_start", (event, ctx) => {
    if (pi.getFlag("no-question-guide")) return;
    event.systemPromptOptions.promptGuidelines.push(...GUIDE);
    if (!ctx.sessionManager.getEntries().some((entry) => entry.type === "custom" && entry.customType === GUIDE_TYPE)) {
      pi.appendEntry(GUIDE_TYPE, { guidelines: GUIDE });
    }
  });

  pi.registerMarkdownTransformer((markdown, context) =>
    context.messageType === "assistant" && !context.isStreaming && texts.has(markdown.trim()) ? "" : markdown,
  );

  const refresh = (ctx: ExtensionContext) => {
    context = ctx;
    texts.clear();
    replies.clear();
    const branch = ctx.sessionManager.getBranch();
    for (const entry of branch) {
      if (entry.type === "message" && entry.message.role === "assistant") {
        replies.set(entry.message.timestamp, entry.message.content.map((block) => block.type === "text" ? block.text : block.type === "toolCall" && block.name === "post_message" && typeof block.arguments.message === "string" ? block.arguments.message : undefined));
      }
    }
    newest.clear();
    for (const entry of branch) {
      if (entry.type !== "custom" || entry.customType !== TYPE || !entry.data) continue;
      const data = entry.data as Data;
      if (markdownFor(data) === undefined) continue;
      newest.set(key(data.reply), entry.id);
      analysed.add(key(data.reply));
    }
    for (const entry of branch) {
      if (entry.type !== "custom" || entry.customType !== TYPE || !entry.data) continue;
      const data = entry.data as Data;
      if (!data.reply || newest.get(key(data.reply)) !== entry.id) continue;
      const markdown = markdownFor(data);
      if (markdown !== undefined && validQuestions(data, markdown).length) texts.add(markdown.trim());
    }
  };
  const reset = (ctx: ExtensionContext) => {
    generation++;
    pending.clear();
    analysed.clear();
    refresh(ctx);
  };
  pi.on("session_tree", (_event, ctx) => reset(ctx));
  pi.on("session_compact", (_event, ctx) => reset(ctx));
  pi.on("session_shutdown", () => { generation++; });
  pi.on("session_start", (_event, ctx) => {
    reset(ctx);
    if (ctx.mode !== "tui") return;
    editor = ctx.ui;
    ctx.ui.setWidget(TYPE, (current) => {
      tui = current;
      const terminal = current.terminal as { write(data: string): void };
      if (!patched.has(current)) {
        patched.add(current);
        const write = terminal.write.bind(terminal);
        terminal.write = (data) => write(data.includes(BUTTON_MOTION) ? data + ANY_MOTION : data);
        const frame = current as unknown as { doRender(): void };
        const doRender = frame.doRender.bind(current);
        frame.doRender = () => {
          for (const [id, root] of pending) if (collapseHidden(root)) pending.delete(id);
          doRender();
        };
        const mouse = current as unknown as { handleMouseEvent?(raw: unknown): void };
        if (mouse.handleMouseEvent) {
          const handle = mouse.handleMouseEvent.bind(current);
          mouse.handleMouseEvent = (raw) => {
            const seen = ++moves;
            handle(raw);
            if (hovered !== undefined && lastHoverMove !== seen) {
              hovered = undefined;
              current.requestRender();
            }
          };
        }
      }
      if ((current as unknown as { altScreenActive?: boolean }).altScreenActive) terminal.write(ANY_MOTION);
      return { render: () => [], invalidate() {} };
    });
  });

  const analyse = (reply: Data["reply"], markdown: string) => {
    const started = generation;
    const id = key(reply);
    if (analysed.has(id)) return;
    analysed.add(id);
    if (!loaded) {
      loaded = loadNative();
      if ("error" in loaded) context.ui.notify(`${TYPE}: ${loaded.error}`, "error");
    }
    if ("error" in loaded) return;
    loaded.native
      .questions(markdown)
      .then((json) => {
        if (started !== generation) return;
        const questions = JSON.parse(json) as Analysis[];
        if (questions.length === 0) return;
        const data: Data = {
          reply,
          annotations: questions.map((question) => ({ type: "question", ...question })),
        };
        if (markdownFor(data) === undefined) return;
        if (validQuestions(data, markdown).length) texts.add(markdown.trim());
        pi.appendEntry<Data>(TYPE, data);
        refresh(context);
        tui?.invalidate();
        tui?.requestRender();
      })
      .catch((error) => {
        if (failed) return;
        failed = true;
        context.ui.notify(`${TYPE}: the analysis failed: ${error instanceof Error ? error.message : error}`, "error");
      });
  };
  pi.events.on("koa:post", (event: { reply: Data["reply"]; markdown: string }) => {
    const { reply, markdown } = event;
    const blocks = replies.get(reply.at) ?? [];
    blocks[reply.block] = markdown;
    replies.set(reply.at, blocks);
    analyse(reply, markdown);
  });
  pi.on("message_end", (event, ctx) => {
    context = ctx;
    const message = event.message as { role: string; timestamp: number; stopReason?: string; content: { type: string; text?: string }[] };
    if (message.role !== "assistant" || message.stopReason !== "stop") return;
    replies.set(message.timestamp, message.content.map((block) => block.type === "text" ? block.text : undefined));
    for (const [index, block] of message.content.entries()) {
      const markdown = block.type === "text" ? block.text : undefined;
      if (markdown) analyse({ at: message.timestamp, block: index, length: Array.from(markdown).length }, markdown);
    }
  });

  const outputPad = SettingsManager.create(process.cwd(), getAgentDir()).getOutputPad();

  pi.registerEntryRenderer<Data>(TYPE, (entry, _options, theme) => {
    if (!entry.data) return undefined;
    const markdown = markdownFor(entry.data);
    if (markdown === undefined) return undefined;
    const isNewest = () => context.sessionManager.getBranch().findLast((item) => item.type === "custom" && item.customType === TYPE && (item.data as Data)?.reply && key((item.data as Data).reply) === key(entry.data!.reply))?.id === entry.id;
    if (!isNewest()) return undefined;
    const questions = validQuestions(entry.data, markdown);
    if (!questions.length) return undefined;
    const cps = Array.from(markdown);
    const markdownTheme = getMarkdownTheme();
    const root = new Container();
    pending.set(entry.id, root);
    const cut = (from: number, to: number) => cps.slice(from, to).join("");
    const quotes = questions.map(({ range: [start, end] }) =>
      cut(start, end)
        .replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1")
        .split("\n")
        .map(plain)
        .map((line) => line.replace(/[ \t]+/g, " ").trim())
        .filter(Boolean)
        .join("\n"),
    );
    blocks(cps).forEach(([from, to], index) => {
      if (index) root.addChild(new Spacer(1));
      const marks: { at: number; text: string; reply?: Reply }[] = [];
      questions.forEach((question, number) => {
        const [start, end] = question.range;
        if (start >= to || end <= from) return;
        const quote = quotes[number];
        for (const [a, b] of question.options) {
          if (a < from || b > to) continue;
          marks.push({ at: a, text: OPEN, reply: { quote, answer: plain(cut(a, b)) } }, { at: b, text: CLOSE });
        }
        if (end > to) return;
        const labels =
          question.kind === "open"
            ? ["Answer"]
            : [...(question.kind === "yes_no" ? ["Yes", "No"] : question.options.length === 1 ? ["Yes"] : []), "Other"];
        labels.forEach((label, n) => {
          const answer = label === "Answer" || label === "Other" ? "" : label;
          marks.push({ at: end, text: `${n ? "/" : " "}${OPEN}${label}${CLOSE}`, reply: { quote, answer, overwrite: label === "Other" } });
        });
      });
      const ordered = [...marks].sort((a, b) => a.at - b.at);
      const text = cps.slice(from, to);
      for (const mark of [...ordered].reverse()) text.splice(mark.at - from, 0, mark.text);
      const replies = ordered.filter((mark) => mark.reply).map((mark) => mark.reply!);
      root.addChild(
        new Interactive(new Markdown(text.join(""), outputPad, 0, markdownTheme), theme, `${entry.id}:${index}`, replies, (reply) => {
          if (!editor) return;
          const quoted = reply.quote.split("\n").map((line) => `> ${line}`).join("\n");
          const current = editor.getEditorText();
          const head = `${quoted}\n\n`;
          const block = head + reply.answer;
          const found = current.indexOf(head);
          const at = found > 0 && current.slice(found - 2, found) !== "\n\n" ? -1 : found;
          if (at < 0) editor.setEditorText(current.trim() ? `${current}\n\n${block}` : block);
          else if (reply.answer || reply.overwrite) {
            const next = current.indexOf("\n\n> ", at + head.length);
            editor.setEditorText(current.slice(0, at) + block + (next < 0 ? "" : current.slice(next)));
          }
        }),
      );
    });
    const render = root.render.bind(root);
    root.render = (width) => isNewest() && markdownFor(entry.data!) !== undefined ? render(width) : [];
    return root;
  });
}
