// 답변용 작은 마크다운 렌더러 (외부 라이브러리 없음).
// 지원: 제목, **굵게**, *기울임*, ~~취소선~~, `코드`, ```코드 블록```(복사 버튼), 목록(중첩·체크박스),
//      > 인용, --- 구분선, 표(정렬), [링크](http...), 맨 URL.
// 보안: 모든 글자를 먼저 HTML 이스케이프하므로 답변 속 HTML·스크립트는 실행되지 않고 글자로 보인다.
//      링크는 http/https 만 허용한다.
(function () {
  const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

  // 굵게·기울임 등 강조만 처리 (이미 이스케이프된 글자에만 쓴다. 태그 속성은 만들지 않음)
  function emphasis(s) {
    s = s.replace(/\*\*\*([^*\n]+)\*\*\*/g, "<strong><em>$1</em></strong>");
    s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/__([^_\n]+)__/g, "<strong>$1</strong>");
    s = s.replace(/~~([^~\n]+)~~/g, "<del>$1</del>");
    s = s.replace(/(^|[^*\w])\*([^*\s\n][^*\n]*)\*(?!\*)/g, "$1<em>$2</em>");
    s = s.replace(/(^|[^\w])_([^_\s\n][^_\n]*)_(?![\w])/g, "$1<em>$2</em>");
    return s;
  }

  const linkHtml = (url, labelHtml) =>
    `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${labelHtml}</a>`;

  function inline(src) {
    // 보안: 코드·링크를 원래 글자 상태에서 먼저 '자리표시자'로 빼 두고, 남은 글자를 이스케이프한 뒤
    // 마지막에 한 번만 HTML로 조립한다. 이미 만든 HTML 위에서 다시 바꾸기를 하지 않으므로
    // 링크 주소가 속성 밖으로 새어 나가 이벤트 속성 등이 끼어드는 일이 없다.
    const parts = [];
    const hold = html => { parts.push(html); return `\u0000${parts.length - 1}\u0000`; };
    let s = src.replace(/\u0000/g, "");
    s = s.replace(/`([^`\n]+)`/g, (_, c) => hold(`<code>${esc(c)}</code>`));
    s = s.replace(/\[([^\]\n]+)\]\((https?:\/\/[^()\s]+)\)/g, (_, t, u) => hold(linkHtml(u, emphasis(esc(t)))));
    s = s.replace(/(^|[\s(])(https?:\/\/[^\s<>()\u0000]+[^\s<>().,!?;:'"\u0000])/g, (_, pre, u) => pre + hold(linkHtml(u, esc(u))));
    s = emphasis(esc(s));
    return s.replace(/\u0000(\d+)\u0000/g, (_, i) => parts[+i]);
  }

  const splitRow = line => {
    let s = line.trim();
    if (s.startsWith("|")) s = s.slice(1);
    if (s.endsWith("|")) s = s.slice(0, -1);
    return s.split("|").map(c => c.trim());
  };
  const SEP = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;
  const LIST = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;

  function render(md) {
    const lines = md.replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      // 코드 블록 (스트리밍 중 닫히지 않은 블록도 끝까지 코드로 보여 줌)
      const fm = line.match(/^\s*(```|~~~)\s*([\w+#.-]*)\s*$/);
      if (fm) {
        const body = [];
        let j = i + 1;
        while (j < lines.length && !lines[j].trim().startsWith(fm[1])) body.push(lines[j++]);
        out.push(`<div class="md-code"><div class="md-code-head"><span>${esc(fm[2] || "code")}</span>` +
                 `<button class="md-copy" type="button">📋 코드 복사</button></div><pre><code>${esc(body.join("\n"))}</code></pre></div>`);
        i = j + 1; continue;
      }
      // 표
      if (line.includes("|") && i + 1 < lines.length && SEP.test(lines[i + 1])) {
        const head = splitRow(line);
        const align = splitRow(lines[i + 1]).map(c => c.startsWith(":") && c.endsWith(":") ? "center" : c.endsWith(":") ? "right" : "");
        const rows = [];
        let j = i + 2;
        while (j < lines.length && lines[j].includes("|") && lines[j].trim()) rows.push(splitRow(lines[j++]));
        const cell = (tag, c, k) => `<${tag}${align[k] ? ` style="text-align:${align[k]}"` : ""}>${inline(c)}</${tag}>`;
        out.push(`<div class="md-table"><table><thead><tr>${head.map((c, k) => cell("th", c, k)).join("")}</tr></thead><tbody>` +
                 rows.map(r => `<tr>${head.map((_, k) => cell("td", r[k] || "", k)).join("")}</tr>`).join("") + `</tbody></table></div>`);
        i = j; continue;
      }
      // 제목
      const hm = line.match(/^(#{1,6})\s+(.*?)\s*#*\s*$/);
      if (hm) { const l = Math.min(4, hm[1].length); out.push(`<h${l}>${inline(hm[2])}</h${l}>`); i++; continue; }
      // 구분선
      if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) { out.push("<hr>"); i++; continue; }
      // 인용
      if (/^\s*>/.test(line)) {
        const q = [];
        while (i < lines.length && /^\s*>/.test(lines[i])) q.push(lines[i++].replace(/^\s*>\s?/, ""));
        out.push(`<blockquote>${render(q.join("\n"))}</blockquote>`);
        continue;
      }
      // 목록 (들여쓰기로 중첩)
      if (LIST.test(line)) {
        const items = [];
        while (i < lines.length) {
          const m = lines[i].match(LIST);
          if (m) { items.push({ ind: m[1].replace(/\t/g, "    ").length, ord: /\d/.test(m[2]), num: parseInt(m[2], 10), text: m[3] }); i++; }
          else if (lines[i].trim() && /^\s{2,}/.test(lines[i]) && items.length) { items[items.length - 1].text += " " + lines[i].trim(); i++; }
          else break;
        }
        for (let pos = 0; pos < items.length;) {
          const r = listHtml(items, pos, items[pos].ind);
          out.push(r.html); pos = r.next;
        }
        continue;
      }
      if (!line.trim()) { i++; continue; }
      // 문단 (연속된 줄은 줄바꿈 유지)
      const para = [];
      while (i < lines.length && lines[i].trim() && !/^\s*(```|~~~|#{1,6}\s|>|([-*_])(\s*\2){2,}\s*$)/.test(lines[i]) &&
             !LIST.test(lines[i]) && !(lines[i].includes("|") && i + 1 < lines.length && SEP.test(lines[i + 1]))) {
        para.push(inline(lines[i++]));
      }
      if (para.length) out.push(`<p>${para.join("<br>")}</p>`);
      else { out.push(`<p>${inline(lines[i++])}</p>`); }
    }
    return out.join("");
  }

  function listHtml(items, start, ind) {
    const ord = items[start]?.ord;
    let html = ord ? `<ol${items[start].num > 1 ? ` start="${items[start].num}"` : ""}>` : "<ul>";
    let k = start;
    while (k < items.length && items[k].ind >= ind) {
      if (items[k].ind === ind && items[k].ord !== ord) break;  // 글머리표 ↔ 번호 목록이 바뀌면 새 목록
      if (items[k].ind > ind) {
        const sub = listHtml(items, k, items[k].ind);
        html = html.replace(/<\/li>$/, sub.html + "</li>");
        k = sub.next; continue;
      }
      let t = items[k].text;
      const task = t.match(/^\[([ xX])\]\s+(.*)$/);
      t = task ? `<span class="md-task">${task[1].trim() ? "☑" : "☐"}</span> ${inline(task[2])}` : inline(t);
      html += `<li>${t}</li>`;
      k++;
    }
    return { html: html + (ord ? "</ol>" : "</ul>"), next: k };
  }

  window.renderMarkdown = render;
})();
