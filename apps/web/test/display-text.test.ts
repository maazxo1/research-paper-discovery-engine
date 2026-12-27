import { describe, expect, it } from "vitest";
import { displayTitle, displayVenue } from "../src/lib/display-text.js";

describe("displayTitle", () => {
  it.each([
    ["LEARNING TO REPRESENT EDITS", "Learning to Represent Edits"],
    ["mixup: BEYOND EMPIRICAL RISK MINIMIZATION", "mixup: Beyond Empirical Risk Minimization"],
    [
      "DIGITAL IMAGE CLASSIFICATION OF HERBAL LEAVES USING KNN AND CNN WITH GLCM FEATURES",
      "Digital Image Classification of Herbal Leaves Using KNN and CNN with GLCM Features",
    ],
    [
      "UNCERTAINTY-AWARE LLM-AS-A-JUDGE EVALUATION: THE CASE FOR IOT",
      "Uncertainty-Aware LLM-as-a-Judge Evaluation: The Case for IoT",
    ],
    [
      "INTERACTIVE LANGUAGE ACQUISITION IN A 2D WORLD",
      "Interactive Language Acquisition in a 2D World",
    ],
    [
      "Published as a conference paper at ICLR 2021 LEARNING NEURAL GENERATIVE DYNAMICS",
      "Learning Neural Generative Dynamics",
    ],
    ["Workshop track -ICLR 2018 DLVM: A MODERN COMPILER", "DLVM: A Modern Compiler"],
    ["RESPONSE AND ORCHESTRATION (DECA)", "Response and Orchestration (DECA)"],
    ["TEACHER'S OPINIONS ON E-ASSESSMENT", "Teacher's Opinions on E-Assessment"],
    ["SISTEM INFORMASI DAN MEDIA PEMBELAJARAN", "Sistem Informasi dan Media Pembelajaran"],
  ])("writes %s normally", (from, to) => {
    expect(displayTitle(from)).toBe(to);
  });

  it.each([
    "Attention Is All You Need",
    "BERT: Pre-training of Deep Bidirectional Transformers",
    "LSTM-CRF",
    "BERT, GPT AND YOLO",
    "深度学习综述",
  ])("leaves %s alone", (t) => {
    expect(displayTitle(t)).toBe(t);
  });

  it("names a missing title", () => {
    expect(displayTitle("")).toBe("Untitled");
  });
});

describe("displayVenue", () => {
  it.each([
    ["neural information processing systems", "Neural Information Processing Systems"],
    ["journal of new results in science", "Journal of New Results in Science"],
    ["physica status solidi (a)", "Physica Status Solidi (a)"],
    ["KNOWLEDGE ORGANIZATION", "Knowledge Organization"],
    [
      "INTERNATIONAL CONFERENCE ON MULTIMODAL INTERACTION",
      "International Conference on Multimodal Interaction",
    ],
  ])("writes %s normally", (from, to) => {
    expect(displayVenue(from)).toBe(to);
  });

  it.each([
    "interactions",
    "i-com",
    "code4lib",
    "arXiv (Cornell University)",
    "NeurIPS",
    "IEEE Access",
    "",
  ])("leaves %s alone", (v) => {
    expect(displayVenue(v)).toBe(v);
  });
});
