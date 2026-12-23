import { createRequire } from "node:module";
import { dirname, join } from "node:path";

export const GUIDE = [
  'When you need a decision or input from the user, ask it as a question that ends with "?", at the end of your reply.',
  "Put one question in one sentence or one list item.",
  'For a choice, name the alternatives in the question ("Should I A, B, or C?") or list them as items directly under the question.',
  'For a proposal, ask for the go-ahead ("Should I do X?"). Do not only write "I recommend X".',
  "Do not ask questions in text that comes before a tool call. Ask only when you stop.",
];

let loaded;
export const load = () => (loaded ??= loadNative());
function loadNative() {
  const platform = `${process.platform}-${process.arch}`;
  if (!["darwin-arm64", "linux-arm64", "linux-x64"].includes(platform)) return { error: `${platform} is not supported` };
  const name = `@andreypopp/pi-infer-questions-${platform}`;
  const require = createRequire(import.meta.url);
  let root;
  try {
    root = dirname(require.resolve(`${name}/package.json`));
  } catch {
    return { error: `the package ${name} is not installed; install with optional dependencies enabled` };
  }
  try {
    const addon = require(join(root, "questions.node"));
    addon.start(join(root, "models"));
    return { native: addon };
  } catch (error) {
    return { error: `the module or the models in ${root} do not load: ${error instanceof Error ? error.message : error}` };
  }
}

export async function annotate(markdown) {
  const { native, error } = load();
  if (error !== undefined) throw new Error(error);
  const questions = JSON.parse(await native.questions(markdown));
  return validQuestions(questions.map((question) => ({ type: "question", ...question })), markdown);
}

export function validQuestions(annotations, markdown) {
  const cps = Array.from(markdown);
  const range = (value, from = 0, to = cps.length) =>
    Array.isArray(value) && value.length === 2 && value.every(Number.isInteger) && value[0] >= from && value[0] < value[1] && value[1] <= to;
  if (!Array.isArray(annotations)) return [];
  const disjoint = (items, span) => {
    let end = 0;
    return items.sort((a, b) => span(a)[0] - span(b)[0]).filter((item) => {
      const [start, stop] = span(item);
      if (start < end) return false;
      end = stop;
      return true;
    });
  };
  return disjoint(annotations.flatMap((annotation) => {
    if (!annotation || annotation.type !== "question" || !["choice", "yes_no", "open"].includes(annotation.kind) || !range(annotation.range) || !Array.isArray(annotation.options)) return [];
    return [{ ...annotation, options: annotation.kind === "choice" ? disjoint(annotation.options.filter((option) => range(option, ...annotation.range)), (option) => option) : [] }];
  }), (annotation) => annotation.range);
}
