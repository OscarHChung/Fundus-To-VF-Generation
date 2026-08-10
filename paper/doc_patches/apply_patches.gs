/**
 * Fundus2VF Paper Draft — surgical in-place patch applier.
 *
 * Paste this whole file into Extensions > Apps Script on the doc.
 * Requires the "Google Docs API" advanced service (Services + > Google Docs API > Add).
 *
 * Safety model:
 *   - every `find` must match EXACTLY ONCE, or nothing is applied
 *   - literal text matching (no regex), so 4.102 / (95% CI) / p < 0.05 are safe
 *   - DRY_RUN reports match counts without touching the doc
 *   - a timestamped backup copy is made before any write
 *
 * Zotero: never put a citation superscript number in `find` or `replace`, and never
 * start a `find` immediately after one — replaceAllText gives the new text the
 * formatting of the first replaced character, which would make it a superscript link.
 * Click Zotero > Refresh in the doc after every batch.
 */

const DOC_ID     = '195LR4m2hvNTfbwAgPA4PQmBTYVgWpNDqGqoMQJtHMwk';
const DRY_RUN    = true;   // set to false to actually write
const BACKUP_COPY = true;  // timestamped copy in Drive before writing

// ---- paste the generated round_N.json array between the brackets ----
const PATCHES = [
  // { "find": "...", "replace": "...", "why": "..." },
];
// ---------------------------------------------------------------------

function applyPatches() {
  if (!PATCHES.length) { log_('No patches loaded. Paste the JSON array into PATCHES.'); return; }

  const text = docPlainText_(Docs.Documents.get(DOC_ID));
  const problems = [];

  // 1. each find string must be unique in the document
  PATCHES.forEach(function (p, i) {
    const n = countOccurrences_(text, p.find);
    let note = '';
    if (n === 0) {
      const m = countOccurrences_(normalize_(text), normalize_(p.find));
      if (m > 0) note = '  <-- ' + m + ' match(es) after normalizing punctuation: your find string ' +
                        'uses straight quotes/hyphens where the doc has curly quotes or en-dashes';
    }
    log_('#' + (i + 1) + ' [' + (n === 1 ? ' OK ' : 'FAIL') + '] ' + n + ' match  ' + (p.why || ''));
    if (n !== 1) problems.push('#' + (i + 1) + ': ' + n + ' match(es)' + note + '\n      find: ' + p.find);
  });

  // 2. patches must not interfere with each other
  PATCHES.forEach(function (a, i) {
    PATCHES.forEach(function (b, j) {
      if (i !== j && a.find === b.find) problems.push('#' + (i + 1) + ' and #' + (j + 1) + ' share a find string');
      if (i !== j && b.replace && b.replace.indexOf(a.find) !== -1) {
        problems.push('#' + (j + 1) + "'s replacement contains #" + (i + 1) + "'s find string — they would cascade");
      }
    });
  });

  if (problems.length) {
    log_('\nABORTED — nothing written. ' + problems.length + ' problem(s):\n\n' + dedupe_(problems).join('\n'));
    return;
  }

  if (DRY_RUN) {
    log_('\nDRY RUN OK — all ' + PATCHES.length + ' patches match exactly once.' +
         '\nSet DRY_RUN = false and Run again to apply.');
    return;
  }

  if (BACKUP_COPY) {
    const f = DriveApp.getFileById(DOC_ID);
    const name = 'BACKUP ' + f.getName() + ' ' +
                 Utilities.formatDate(new Date(), Session.getScriptTimeZone(), 'yyyy-MM-dd HH.mm');
    f.makeCopy(name);
    log_('\nBackup copy created: ' + name);
  }

  const requests = PATCHES.map(function (p) {
    return { replaceAllText: { containsText: { text: p.find, matchCase: true }, replaceText: p.replace } };
  });
  const res = Docs.Documents.batchUpdate({ requests: requests }, DOC_ID);

  let total = 0;
  (res.replies || []).forEach(function (r, i) {
    const c = (r.replaceAllText && r.replaceAllText.occurrencesChanged) || 0;
    total += c;
    log_('#' + (i + 1) + ' applied ' + c);
  });
  log_('\nDone — ' + total + ' replacement(s) from ' + PATCHES.length + ' patch(es).' +
       '\nNOW: open the doc and click Zotero > Refresh, then check the superscripts still run 1..N in order.');
}

// ---- helpers ----

function docPlainText_(doc) {
  const out = [];
  (function walk(elems) {
    (elems || []).forEach(function (e) {
      if (e.paragraph) {
        (e.paragraph.elements || []).forEach(function (pe) {
          if (pe.textRun && pe.textRun.content) out.push(pe.textRun.content);
        });
      } else if (e.table) {
        (e.table.tableRows || []).forEach(function (row) {
          (row.tableCells || []).forEach(function (cell) { walk(cell.content); });
        });
      } else if (e.tableOfContents) {
        walk(e.tableOfContents.content);
      }
    });
  })(doc.body && doc.body.content);
  return out.join('');
}

function countOccurrences_(hay, needle) {
  if (!needle) return -1;
  let n = 0, i = hay.indexOf(needle);
  while (i !== -1) { n++; i = hay.indexOf(needle, i + needle.length); }
  return n;
}

function normalize_(s) {
  return s.replace(/[‘’]/g, "'").replace(/[“”]/g, '"')
          .replace(/[–—]/g, '-').replace(/ /g, ' ');
}

function dedupe_(a) { return a.filter(function (v, i) { return a.indexOf(v) === i; }); }

function log_(m) { Logger.log(m); console.log(m); }
