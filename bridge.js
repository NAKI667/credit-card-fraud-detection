(function () {
  'use strict';
  function init() {
    var frame = document.getElementById('storyFrame'), desk = document.getElementById('desk'), back = document.getElementById('storyBack');
    if (!frame || !desk) return;
    var origin = /^https?:$/.test(location.protocol) ? location.origin : '*';
    var mode = null, ready = false, pending = false;
    var pick = function (v) { return v === 0 || v === 1 ? v : null; };
    try { ready = !!(frame.contentDocument && frame.contentDocument.URL === 'about:srcdoc' && frame.contentDocument.readyState === 'complete'); } catch (_) {}
    function syncStory() {
      if (!ready) pending = true;
      var b = window.kartBridge, c = b && b.current ? b.current() : null;
      if (!c || !frame.contentWindow) return;
      if (ready) pending = false;
      frame.contentWindow.postMessage({ kind: 'syncStory', choice: pick(c.choice), lang: c.lang === 'en' ? 'en' : 'tr', light: !!c.light }, origin);
    }
    function show(toDesk, sync) {
      var next = toDesk ? 'desk' : 'story', changed = mode !== next, el = toDesk ? back : frame;
      mode = next; frame.hidden = toDesk; desk.hidden = !toDesk;
      if (changed) { window.scrollTo(0, 0); if (el && el.focus) el.focus({ preventScroll: true }); }
      if (!toDesk && sync) syncStory();
    }
    function route() { show(/^#[ABC]$/.test(location.hash), mode === 'desk'); }
    frame.addEventListener('load', function () { ready = true; if (pending) syncStory(); });
    if (back) back.addEventListener('click', function (e) {
      e.preventDefault();
      if (location.hash !== '#story') location.hash = '#story';
      show(false, true);
    });
    window.addEventListener('message', function (e) {
      if (e.source !== frame.contentWindow || (e.origin !== 'null' && e.origin !== location.origin)) return;
      var d = e.data, b = window.kartBridge;
      if (!d || typeof d !== 'object' || d.kind !== 'openDesk') return;
      var cur = b && b.current ? b.current() : {};
      if (b && b.enter) b.enter({ choice: pick(d.choice), lang: d.lang === 'tr' || d.lang === 'en' ? d.lang : (cur.lang === 'en' ? 'en' : 'tr'), light: typeof d.light === 'boolean' ? d.light : !!cur.light });
      if (location.hash !== '#B') location.hash = '#B';
      show(true, false);
    });
    window.addEventListener('hashchange', route);
    route();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init, { once: true }); else init();
})();

