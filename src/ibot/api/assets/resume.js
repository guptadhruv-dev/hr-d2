const assets = "/hrd2-assets/pdfjs/";

export async function readResume(file, maxLength) {
  if (file.size > 10 * 1024 * 1024) {
    throw new Error("Choose a PDF under 10 MB or paste your résumé text.");
  }
  let pdfjs;
  try {
    pdfjs = await import(assets + "build/pdf.mjs");
  } catch {
    throw new Error("PDF import is unavailable on this robot. You can paste your résumé text.");
  }
  pdfjs.GlobalWorkerOptions.workerSrc = assets + "build/pdf.worker.mjs";
  const task = pdfjs.getDocument({
    data: await file.arrayBuffer(),
    cMapUrl: assets + "web/cmaps/",
    standardFontDataUrl: assets + "web/standard_fonts/",
    wasmUrl: assets + "web/wasm/",
    isEvalSupported: false,
  });
  try {
    let pdf;
    try {
      pdf = await task.promise;
    } catch (error) {
      throw new Error(error.name === "PasswordException"
        ? "This PDF is password-protected. Import an unlocked copy or paste its text."
        : "This PDF could not be opened. Try another PDF or paste its text.");
    }
    const pages = [];
    let length = 0;
    for (let pageNumber = 1; pageNumber <= pdf.numPages && length <= maxLength; pageNumber++) {
      const page = await pdf.getPage(pageNumber);
      const { items } = await page.getTextContent();
      const text = items.map((item) => item.str === undefined
        ? "" : item.str + (item.hasEOL ? "\n" : " ")).join("").trim();
      if (text) {
        pages.push(text);
        length += text.length + 2;
      }
      page.cleanup();
    }
    const text = pages.join("\n\n");
    if (!text) throw new Error("This PDF has no selectable text. Paste the résumé text instead.");
    return { text: text.slice(0, maxLength), truncated: text.length > maxLength };
  } finally {
    await task.destroy();
  }
}
