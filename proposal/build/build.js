// Build the course project proposal as a Word document.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell,
  AlignmentType, LevelFormat, HeadingLevel, WidthType, BorderStyle, ShadingType,
  Footer, PageNumber,
} = require("docx");

const OUTPUT_PATH = process.argv[2] || path.join(__dirname, "..", "proposal.docx");
const FIGURE_PATH = path.join(__dirname, "pipeline.png");
const FONT = "Times New Roman";
const BODY_SIZE = 24; // half-points: 12 pt
const TABLE_SIZE = 20; // 10 pt
const REFERENCE_SIZE = 20; // 10 pt
const CONTENT_WIDTH = 9360; // 6.5 inches in DXA
const LINE = 240; // single line spacing

// --- Inline markup: **bold**, *italic*, _{subscript}, ^{superscript}, `code`, [[placeholder]] ---
function runs(text, base = {}) {
  const pattern = /(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\}|`[^`]+`|\[\[[^\]]+\]\])/g;
  const parts = text.split(pattern).filter((part) => part !== "");
  return parts.map((part) => {
    const options = { font: FONT, size: base.size || BODY_SIZE, ...base };
    if (part.startsWith("**")) return new TextRun({ ...options, text: part.slice(2, -2), bold: true });
    if (part.startsWith("_{")) return new TextRun({ ...options, text: part.slice(2, -1), subScript: true });
    if (part.startsWith("^{")) return new TextRun({ ...options, text: part.slice(2, -1), superScript: true });
    if (part.startsWith("`")) return new TextRun({ ...options, text: part.slice(1, -1), font: "Courier New", size: (base.size || BODY_SIZE) - 2 });
    if (part.startsWith("[[")) return new TextRun({ ...options, text: part.slice(2, -2), highlight: "yellow" });
    if (part.startsWith("*")) return new TextRun({ ...options, text: part.slice(1, -1), italics: true });
    return new TextRun({ ...options, text: part });
  });
}

function paragraph(text, options = {}) {
  return new Paragraph({ children: runs(text), spacing: { after: 100, line: LINE }, alignment: AlignmentType.JUSTIFIED, ...options });
}

function heading(text, level) {
  return new Paragraph({ heading: level, children: [new TextRun({ text, font: FONT })] });
}

function listItem(text, reference) {
  return new Paragraph({ numbering: { reference, level: 0 }, children: runs(text), spacing: { after: 60, line: LINE }, alignment: AlignmentType.JUSTIFIED });
}

function equation(text) {
  return new Paragraph({ children: runs(text), alignment: AlignmentType.CENTER, spacing: { before: 40, after: 100 } });
}

function caption(text) {
  return new Paragraph({ children: runs(text, { size: 20 }), spacing: { before: 100, after: 60 }, keepNext: true });
}

const CELL_BORDER = { style: BorderStyle.SINGLE, size: 4, color: "999999" };

function table(headers, rows, widths) {
  const total = widths.reduce((sum, width) => sum + width, 0);
  if (total !== CONTENT_WIDTH) throw new Error(`Column widths sum to ${total}, not ${CONTENT_WIDTH}`);
  const makeCell = (text, columnIndex, isHeader) => new TableCell({
    width: { size: widths[columnIndex], type: WidthType.DXA },
    borders: { top: CELL_BORDER, bottom: CELL_BORDER, left: CELL_BORDER, right: CELL_BORDER },
    shading: isHeader ? { fill: "E7ECF2", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 40, bottom: 40, left: 90, right: 90 },
    children: [new Paragraph({ children: runs(text, { size: TABLE_SIZE, bold: isHeader }) })],
  });
  return new Table({
    width: { size: CONTENT_WIDTH, type: WidthType.DXA },
    columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, children: headers.map((text, index) => makeCell(text, index, true)) }),
      ...rows.map((row) => new TableRow({ children: row.map((text, index) => makeCell(text, index, false)) })),
    ],
  });
}

function spacer() {
  return new Paragraph({ children: [], spacing: { after: 60 } });
}

// --- Content ---
const content = [];

content.push(new Paragraph({
  heading: HeadingLevel.TITLE,
  alignment: AlignmentType.CENTER,
  children: [new TextRun({ text: "Does AI Help at Small Scale? Testing NVIDIA’s Ising Pre-Decoder on Small Surface Codes", font: FONT })],
}));
content.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 }, children: runs("Project proposal: Introduction to Quantum Computing") }));
content.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: runs("[[Your name]]  ·  [[Student ID]]  ·  18 November 2026") }));

content.push(heading("Summary", HeadingLevel.HEADING_1));
content.push(paragraph("In April 2026, NVIDIA released *Ising*, open neural-network *pre-decoders* that remove local errors before the standard matching decoder, PyMatching, corrects the rest. Two papers disagree about small codes. For the two models that match its released checkpoints, NVIDIA reports 1.29× to 1.71× fewer logical errors at code distance 5 in its own simulated layout [10]. Manor et al. applied the same models to Google’s Willow layout at distances 3, 5 and 7. They found no advantage on hardware data, and an error rate that rises with distance both on hardware and in simulation; they attribute this to the change of layout [12]. We will (1) independently repeat NVIDIA’s comparison at distances 3, 5 and 7 with a paired statistical test, and (2) change only the layout, and then only the noise, to test that explanation directly."));

// 1. Background
content.push(heading("1. Background", HeadingLevel.HEADING_1));
content.push(paragraph("**Quantum error correction.** Qubits fail often. Quantum error correction (QEC) stores one *logical* qubit in many *physical* qubits and repeatedly measures *stabilizer checks*: parities of a few qubits that reveal errors without measuring, and so destroying, the stored state [1]. The three-qubit bit-flip code stores α|0⟩ + β|1⟩ as α|000⟩ + β|111⟩ and measures Z_{1}Z_{2} and Z_{2}Z_{3}. A flip of qubit 1, 2 or 3 gives the check pattern (*syndrome*) 10, 11 or 01, and a *decoder* maps each syndrome to its correction [1]. The *surface code* extends this idea to a d × d grid of data qubits with X-type and Z-type checks; a code of *distance d* corrects up to ⌊(d − 1)/2⌋ errors [2]. Google’s Willow processor ran surface-code memories at d = 5 and 7, and its logical error rate fell by Λ = 2.14 ± 0.02 each time d grew by two [3]."));
content.push(paragraph("**Memory experiments.** One *shot* prepares a logical state, runs T rounds of checks and measures all qubits. A *detector* fires when a check outcome differs from its expected value. The *observable* records whether the logical qubit flipped. The decoder sees only the detectors and predicts the observable; a wrong prediction is a *logical error*, and the *logical error rate* p_{L} is the fraction of shots with one. Circuits of Clifford gates with Pauli noise can be simulated efficiently on a classical computer [13], and Stim does this fast [14], so the whole study runs in simulation on a laptop."));
content.push(paragraph("**Decoders.** Minimum-weight perfect matching pairs fired detectors along the most likely error chains; PyMatching 2 implements it [4]. Its standard mode is *uncorrelated*; a *correlated* mode adds “a second decoding pass using reweighted edges” [10] and is the “best classical baseline” in NVIDIA’s repository [11]. Neural networks can also decode [5, 6]. A *pre-decoder* is a fast local decoder that handles simple errors before a global decoder handles the rest [7, 8]. NVIDIA’s Ising pre-decoder is a 3D convolutional network that removes “the majority of physical errors before passing residual syndromes to a downstream global decoder” [10]. Two public checkpoints exist, Fast and Accurate, with *receptive fields* (the window the network sees) R = 9 and R = 13. Each is trained on a distance-R code with R rounds, under uniform circuit-level depolarizing noise on NVIDIA’s own circuit layout [10, 11]. At d = 13 and physical error rate p = 0.003 on a GB300 GPU, NVIDIA reports Accurate plus PyMatching as 2.25× faster and 1.53× more accurate than PyMatching alone [9]."));
content.push(paragraph("**Two results at small distance.** Table 1 compares them. Manor et al. found that the per-cycle error rate of Ising-fast on Willow data *rose* from 1.47 × 10^{−2} at d = 3 to 2.69 × 10^{−2} at d = 7, while matching improved, and that “the rise repeats on all four synthetic models”. They interpret this as a mapping penalty, “independent of the noise model”, that “grows with the lattice” [12]. NVIDIA’s paper also notes that its R = 9 model slightly underperforms PyMatching alone at lower p [10]."));
content.push(caption("**Table 1.** The two results."));
content.push(table(
  ["", "NVIDIA paper [10]", "Manor et al. [12]"],
  [
    ["Run by", "The model developers", "An independent group"],
    ["Layout", "NVIDIA’s own (native)", "Willow, mapped onto the training lattice"],
    ["Noise", "Simulated uniform depolarizing", "Willow hardware data; four simulated models"],
    ["Small-d result", "d = 5, X basis, models 1 and 4: 1.29× to 1.71× fewer errors (p = 0.003, 0.006)", "d = 3, 5, 7: no advantage in 278 of 280 evaluations; error rate rises with d"],
  ],
  [1600, 3880, 3880],
));
content.push(spacer());

// 2. Problem statement
content.push(heading("2. Problem statement", HeadingLevel.HEADING_1));
content.push(paragraph("The two results differ in who ran them, in the layout and in the noise. Manor et al. varied the noise but always used the mapped layout, so the layout explanation has not been tested directly. Within the sources we searched (16 November 2026), three gaps remain: the native-layout gain at small distance is reported only by the developers (d = 5, X basis, plus one example run at d = 7 in the repository [11]); no native-layout result exists at d = 3; and no study changes only the layout, or only the noise, with everything else fixed."));
content.push(paragraph("**RQ1 (replication).** In NVIDIA’s native layout and noise model, does the Ising pre-decoder followed by PyMatching give a different logical error rate from PyMatching alone on identical shots at d = 3, 5 and 7?"));
content.push(paragraph("**RQ2 (one-factor changes).** At d = 5 and 7, how does the improvement change when only the code orientation changes, and when only the noise model changes?"));
content.push(paragraph("**H1.** At d = 5 and at d = 7, Ising Fast plus PyMatching has a lower logical error rate than PyMatching alone. Each distance has four test cells (p = 0.003 and 0.006; X and Z bases). At a given distance, H1 is *supported* if at least one cell is lower and none is higher, *refuted* if no cell is lower, and *mixed* otherwise. We report d = 3 and the Accurate checkpoint by the same rule. **H2.** If the layout explanation holds, changing only the orientation reduces the improvement, and changing only the noise does not."));
content.push(paragraph("**Scope.** Simulated noise only, d ≤ 7, the two published checkpoints, no training. An orientation change is only a partial stand-in for the difference between NVIDIA’s layout and Willow’s."));

// 3. Approach
content.push(heading("3. Possible solutions and the chosen approach", HeadingLevel.HEADING_1));
content.push(caption("**Table 2.** Candidate approaches."));
content.push(table(
  ["Approach", "Decision"],
  [
    ["A. Evaluate Ising again on hardware data", "Rejected: layout and noise still change together"],
    ["B. Train our own pre-decoder for small codes", "Rejected: NVIDIA recommends at least 100 epochs of 67 million shots on 8 GPUs [11], and it would test our model, not NVIDIA’s"],
    ["C. Rebuild the Willow mapping in simulation", "Rejected: repeats Manor et al., who already ran four simulated noise models on it"],
    ["D. Native-layout replication, then one-factor changes", "**Chosen**: answers RQ1 and RQ2, and runs on a laptop or a free Colab runtime"],
  ],
  [4000, 5360],
));
content.push(spacer());
content.push(paragraph("Approach D changes one thing at a time. All decoders read identical simulated shots, and only the evaluator sees the true observable (Figure 1). Table 3 fixes how we will read the outcome before any result exists."));
content.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 80, after: 40 },
  keepNext: true,
  children: [new ImageRun({ type: "png", data: fs.readFileSync(FIGURE_PATH), transformation: { width: 600, height: 176 }, altText: { title: "Decoding pipelines", description: "Stim shots go to PyMatching alone (arm A1) and to the Ising pre-decoder followed by PyMatching (arms A2 and A3); an evaluator compares each prediction with the recorded observable flip.", name: "pipeline" } })],
}));
content.push(new Paragraph({ children: runs("**Figure 1.** Arm A1 is PyMatching alone. Arms A2 and A3 place the Ising Fast or Accurate pre-decoder before PyMatching and combine the two corrections. Only the evaluator reads the recorded observable.", { size: 20 }), spacing: { before: 40, after: 120 }, alignment: AlignmentType.JUSTIFIED }));
content.push(caption("**Table 3.** How we will read the outcome."));
content.push(table(
  ["H1 (native layout)", "H2 (one-factor changes)", "Reading"],
  [
    ["Supported", "Orientation change reduces the gain; noise change does not", "Consistent with the layout explanation of Manor et al."],
    ["Supported", "Neither change reduces the gain", "Orientation alone does not explain it; other differences of the Willow mapping must matter"],
    ["Refuted", "Reported", "No gain at this size even natively, so no mismatch is needed to explain Manor et al.; disagrees with NVIDIA’s d = 5 results"],
    ["Mixed", "Reported", "We report each cell and do not generalize"],
  ],
  [1900, 3500, 3960],
));
content.push(spacer());

// 4. Implementation
content.push(heading("4. Implementation details", HeadingLevel.HEADING_1));
content.push(paragraph("**Tools.** Qiskit with the Aer simulator [15] for a warm-up; Stim [14]; PyMatching 2 [4]; NVIDIA’s Ising-Decoding repository at commit 12bbeb1 of 2 November 2026 (the tagged releases v0.1.0 to v0.1.2 lack the offline decode modes we use) [11]; and the Fast and Accurate checkpoints from Hugging Face, which require an access request. By receptive field and size, the checkpoints appear to be the paper’s models 1 and 4; we confirm this from the model cards. Everything runs on a laptop CPU, with a free Google Colab runtime as fallback."));
content.push(paragraph("**Steps.**", { spacing: { after: 60, line: LINE } }));
content.push(listItem("**Warm-up.** Build the bit-flip code in Qiskit (three data qubits, two ancillas), inject each single X error and check the syndromes. With independent flips of probability q, decoding should lower the logical error rate from q to 3q^{2} − 2q^{3}.", "steps"));
content.push(listItem("**Data.** Generate rotated surface-code memory experiments with the repository’s own Stim generator, setting p through its 25-parameter uniform depolarizing mapping (for example p_{CNOT} = p/15 for each two-qubit Pauli) [11]. The generator takes no random seed, so we record every sample file by its SHA-256 digest.", "steps"));
content.push(listItem("**Arms.** A0: always predict “no flip” (chance floor). A1: uncorrelated PyMatching (mode `pymatching_only`). A1c: correlated PyMatching. A2 and A3: Ising Fast or Accurate, then uncorrelated PyMatching (mode `ising_decoding_pymatching`). The primary comparison is A2 against A1, because A2 uses A1 as its global decoder.", "steps"));
content.push(listItem("**Pipeline check.** Repeat the repository’s example run (d = 7, 7 rounds, orientation O1, default noise chosen for p = 0.003, 262,144 shots per basis). The check passes if our A1 rate agrees with the reported 0.002678 (about 1,404 errors in 524,288 shots) under a two-sample test. The A2 value is reported but does not decide whether we continue. To show that no decoder reads the observables, we shuffle them in one file and check that no prediction changes.", "steps"));
content.push(listItem("**Grid (RQ1).** d = 3, 5, 7 with T = d; p = 0.003 and 0.006, the rates in NVIDIA’s tables; X and Z bases; orientation O1. These 12 cells are primary. p = 0.001, 0.002 and 0.004 are exploratory.", "steps"));
content.push(listItem("**One-factor changes (RQ2).** At d = 5 and 7 and p = 0.003, change only the orientation (O2, O3, O4), or only the noise (preparation and measurement errors five times larger). For each setting we compute the ratio p_{L}(A1)/p_{L}(A2) with a 95% bootstrap interval, and call an effect present when this interval does not overlap the unchanged setting’s interval. We first check whether the repository maps all orientations to one internal frame; if it does, the orientation test is not possible, and we report that.", "steps"));
content.push(paragraph("**Analysis.** For each arm and cell with k logical errors in N shots, p_{L} = k/N with a Wilson 95% interval, and the rate per round is ε_{L} = ½[1 − (1 − 2p_{L})^{1/T}]. Because two arms decode the same shots, we count b (A1 wrong, A2 right) and c (A1 right, A2 wrong) and apply the two-sided exact McNemar test [16], with a Holm correction across the 12 primary cells at a family-wise error rate of 5%. Each cell is reported as lower, higher or no detectable difference, with the ratio p_{L}(A1)/p_{L}(A2). We also report Λ = ε_{L}(d)/ε_{L}(d + 2), a single-round-count estimate rather than Google’s fit [3]. The extra values of p, the comparison with A1c and decoding times are exploratory; our timings do not test NVIDIA’s real-time GPU claims.", { spacing: { before: 100, after: 100, line: LINE }, alignment: AlignmentType.JUSTIFIED }));
content.push(paragraph("**Compute and integrity.** Each cell uses at least 2^{18} = 262,144 shots, which gives about 700 logical errors at d = 7 and p ≈ 0.003. Manor et al. measured 5.09 ms per shot for Ising-fast and 9.61 ms for Ising-accurate at d = 7 on 96-core CPU nodes [12], about 22 and 42 minutes per cell; we estimate the whole plan at no more than 20 CPU-hours. In week 1 we time 10^{4} shots per arm, then freeze the grid, shot counts, tests and decision rules in a dated protocol with a SHA-256 digest, before any run. We do not add shots after seeing results."));
content.push(paragraph("**Timeline.** Week 1 (18–24 Nov): setup, checkpoint access, warm-up, timing, protocol, pipeline check. Week 2: RQ1 grid. Week 3: RQ2 and exploratory runs. Week 4 (9–15 Dec): analysis and final report."));
content.push(paragraph("**Risks.** If checkpoint access is delayed, arms A0, A1 and A1c still run. If the code does not install on macOS, we use Colab. If Ising runs slower than estimated, we fix smaller shot counts in the protocol or use a Colab GPU. If the pre-decoder fails at d = 3, H1 needs only d = 5 and 7."));
content.push(paragraph("**Deliverables.** Documented Jupyter notebooks, result files with counts, intervals and test statistics for every cell, and a final report with plots of p_{L} against p for each distance and arm."));

// References
content.push(heading("References", HeadingLevel.HEADING_1));
const references = [
  "M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum Information: 10th Anniversary Edition*. Cambridge University Press, 2010. doi:10.1017/CBO9780511976667.",
  "A. G. Fowler, M. Mariantoni, J. M. Martinis and A. N. Cleland, “Surface codes: Towards practical large-scale quantum computation,” *Phys. Rev. A* 86, 032324, 2012. doi:10.1103/PhysRevA.86.032324.",
  "R. Acharya et al. (Google Quantum AI), “Quantum error correction below the surface code threshold,” *Nature* 638, 920–926, 2025. doi:10.1038/s41586-024-08449-y.",
  "O. Higgott and C. Gidney, “Sparse Blossom: correcting a million errors per core second with minimum-weight matching,” *Quantum* 9, 1600, 2025. doi:10.22331/q-2025-01-20-1600.",
  "G. Torlai and R. G. Melko, “A neural decoder for topological codes,” *Phys. Rev. Lett.* 119, 030501, 2017. doi:10.1103/PhysRevLett.119.030501.",
  "J. Bausch et al., “Learning to decode the surface code with a recurrent, transformer-based neural network,” arXiv:2310.05900, 2023; *Nature* 635, 834–840, 2024.",
  "N. Delfosse, “Hierarchical decoding to reduce hardware requirements for quantum computing,” arXiv:2001.11427, 2020.",
  "C. Chamberland, L. Goncalves, P. Sivarajah, E. Peterson and S. Grimberg, “Techniques for combining fast local decoders with global decoders under circuit-level noise,” *Quantum Sci. Technol.* 8, 045011, 2023. doi:10.1088/2058-9565/ace64d.",
  "T. Lubowe, C. Chamberland, S. Cao, I. Basov and J. Olle, “NVIDIA Ising introduces AI-powered workflows to build fault-tolerant quantum systems,” NVIDIA Technical Blog, 14 April 2026.",
  "C. Chamberland, J. Olle, M. Li, S. Thornton and I. Baratta, “Fast and accurate AI-based pre-decoders for surface codes,” arXiv:2604.12841, 2026.",
  "NVIDIA, “Ising Decoding,” GitHub repository, commit 12bbeb1, 2 November 2026. https://github.com/NVIDIA/Ising-Decoding.",
  "S. J. Manor, L. S. Erhili and Y. Jebbouri, “A sim-to-real study of surface-code decoder benchmarking,” arXiv:2609.04557, 2026.",
  "S. Aaronson and D. Gottesman, “Improved simulation of stabilizer circuits,” *Phys. Rev. A* 70, 052328, 2004. doi:10.1103/PhysRevA.70.052328.",
  "C. Gidney, “Stim: a fast stabilizer circuit simulator,” *Quantum* 5, 497, 2021. doi:10.22331/q-2021-07-06-497.",
  "A. Javadi-Abhari et al., “Quantum computing with Qiskit,” arXiv:2405.08810, 2024.",
  "Q. McNemar, “Note on the sampling error of the difference between correlated proportions or percentages,” *Psychometrika* 12(2), 153–157, 1947. doi:10.1007/BF02295996.",
];
references.forEach((reference) => content.push(new Paragraph({
  numbering: { reference: "references", level: 0 },
  children: runs(reference, { size: REFERENCE_SIZE }),
  spacing: { after: 40, line: LINE },
})));

// --- Document ---
const document = new Document({
  creator: "",
  title: "Project proposal",
  styles: {
    default: { document: { run: { font: FONT, size: BODY_SIZE } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", run: { font: FONT, size: 32, bold: true }, paragraph: { spacing: { before: 0, after: 100 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 27, bold: true }, paragraph: { spacing: { before: 220, after: 80 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 24, bold: true }, paragraph: { spacing: { before: 160, after: 60 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: {
    config: [
      { reference: "steps", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 400, hanging: 300 } } } }] },
      { reference: "references", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "[%1]", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 500 } }, run: { size: REFERENCE_SIZE } } }] },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) },
    children: content,
  }],
});

Packer.toBuffer(document).then((buffer) => {
  fs.writeFileSync(OUTPUT_PATH, buffer);
  console.log(`Wrote ${OUTPUT_PATH}`);
});
