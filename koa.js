import { extension, section } from "koa:extension";
import { annotate, GUIDE, load } from "./questions.js";

let told = false;

export default extension((koa) => ({
  sections: [section("questions", () => GUIDE.map((line) => `- ${line}`).join("\n"))],
  async annotate(markdown) {
    const { error } = load();
    if (error === undefined) return annotate(markdown);
    if (!told) koa.ui.notify(`pi-infer-questions: ${error}`, "error");
    told = true;
    return [];
  },
}));
