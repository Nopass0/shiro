"use strict";
const one = (selector, root = document) => root.querySelector(selector);
const all = (selector, root = document) => Array.from(root.querySelectorAll(selector));
for (const control of all("[data-open]")) {
    control.addEventListener("click", () => document.getElementById(control.dataset.open).showModal());
}
for (const control of all("[data-close]")) {
    control.addEventListener("click", () => control.closest("dialog").close());
}
document.addEventListener("keydown", event => {
    if (event.key !== "/" || event.ctrlKey || event.altKey || event.metaKey ||
        event.target.matches("input,textarea,select")) return;
    const field = one("dialog[open] input[type=search]") ||
        (!one("dialog[open]") && one(".listcard input[type=search]"));
    if (field) {
        event.preventDefault();
        field.focus();
    }
});
const mail = one(".mail-list");
if (mail) {
    const entries = all(".mailrow", mail);
    const field = one("[name=query]");
    const order = one("[name=order]");
    const attached = one("[name=attached]");
    const sort = one("#sort");
    function update() {
        const search = field.value.trim().toLocaleLowerCase("ru");
        const reverse = order.value === "new";
        let n = 0;
        for (const row of entries.sort((a,b) =>
                (Number(a.dataset.index)-Number(b.dataset.index))*(reverse?-1:1))) {
            row.hidden = (attached.checked && row.dataset.has !== "1") ||
                !row.dataset.match.toLocaleLowerCase("ru").includes(search);
            mail.appendChild(row);
            if (!row.hidden) n++;
        }
        mail.scrollTop = 0;
        one("span",sort).textContent = reverse ? "Сначала новые" : "Сначала старые";
        sort.setAttribute("aria-pressed",String(reverse));
        one("#hits").textContent = n ? "Найдено писем · " + n : "Нет совпадений. Проверь слова поиска.";
    }
    sort.addEventListener("click", () => {order.value = order.value === "new" ? "old" : "new"; update();});
    attached.addEventListener("change",update);
    field.addEventListener("input",update);
    field.addEventListener("keydown",event=>{
        if (event.key === "Enter") {
            event.preventDefault();
            one(".mailrow:not([hidden])")?.focus();
        }
    });
    update();
}
const vault = one("#archive-search");
if (vault) {
    vault.addEventListener("input", () => {
        const term = vault.value.trim().toLocaleLowerCase("ru");
        for (const row of all(".backup")) {
            row.hidden = !row.dataset.match.toLocaleLowerCase("ru").includes(term);
            if (row.hidden) one("input",row).checked = false;
        }
        one(".archive-list").scrollTop=0;
    });
    vault.addEventListener("keydown",event=>{
        if (event.key==="Enter") {
            event.preventDefault();
            one(".backup:not([hidden]) input")?.focus();
        }
    });
}
const editor=one("form.editor");
if (editor) {
    function preview() {
        const title=one("#preview-title");
        title.textContent=one("[name=heading]").value || "Название отчёта";
        title.classList.toggle("title",one("[name=style]:checked").value==="title");
        one("#preview-lead").textContent=one("[name=leader]").value || "…";
        one("#preview-value").textContent="Всего "+(one("[name=amount]").value || "…")+" ₽";
        one("#preview-value").classList.toggle("bold",one("[name=emphasis]").checked);
    }
    editor.addEventListener("input",preview);
    preview();
}
const pieces=one("#pieces");
if (pieces) {
    function attach() {
        const names=all("input:checked",pieces).map(x=>one("strong",x.closest("label")).textContent);
        one("#picked").textContent=names.length ? names.join(" · ") : "Пока нет вложений";
    }
    pieces.addEventListener("change",attach);
    attach();
}
// A changed preview is not a saved workbook. Ask for recalculation explicitly.
const filters = one("form.settings:not(.editor)");
const saveBook = one(".data .actions .btn");
if (filters && saveBook) {
    filters.addEventListener("change", () => {
        saveBook.disabled = true;
        saveBook.textContent = "Сначала рассчитай заново";
    });
}
