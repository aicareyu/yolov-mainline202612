'use strict';
// Helpers and navigation shared by the platform views. Each view registers itself with Platform.view().
const Platform = (function(){
  const $ = id => document.getElementById(id);
  const views = {};

  function say(text, bad){
    $('message').textContent = text || '';
    $('message').className = 'message' + (bad ? ' error' : '');
    $('message').hidden = !text;
    if(text && $('message').getBoundingClientRect().top < 0) $('message').scrollIntoView({block:'start'});
  }
  async function call(url, options){
    let response, data;
    try{ response = await fetch(url, options); }
    catch(error){ throw new Error('The application did not answer. Check that it is running.'); }
    try{ data = await response.json(); }
    catch(error){ throw new Error('The application returned an unexpected answer (' + response.status + ').'); }
    if((!data.success && data.error) || !response.ok){
      throw Object.assign(new Error(data.error || 'The request failed (' + response.status + ').'), {status:response.status});
    }
    return data;
  }
  const send = (method, url, body) => call(url, {method:method, headers:{'Content-Type':'application/json'}, body:JSON.stringify(body || {})});
  const post = (url, body) => send('POST', url, body);

  // node('td', {className:'num'}, 'text', child) builds an element. Text is never read as HTML.
  function node(tag, props, ...children){
    const item = Object.assign(document.createElement(tag), props || {});
    item.append(...children.filter(child => child != null && child !== '').map(child => child instanceof Node ? child : String(child)));
    return item;
  }
  function row(cells){
    return node('tr', null, ...cells.map(cell => {
      const [value, name] = Array.isArray(cell) ? cell : [cell, ''];
      return node('td', {className:name}, value);
    }));
  }
  function button(text, action, label, name){
    const item = node('button', {type:'button', className:name || 'link', onclick:action}, text);
    if(label) item.setAttribute('aria-label', label);
    return item;
  }
  function number(title, value, note){
    return node('div', null, node('dt', null, title), node('dd', null, value, note ? node('small', null, note) : null));
  }
  function meter(share, title){
    const bar = node('span', {className:'meter', title:title || ''}, node('i'));
    bar.firstChild.style.width = Math.round(Math.min(Math.max(share || 0, 0), 1) * 100) + '%';
    return bar;
  }
  const words = code => { const text = code.replace(/_/g, ' '); return text[0].toUpperCase() + text.slice(1); };
  const when = text => text ? new Date(text).toLocaleString() : '';
  const count = value => Number(value || 0).toLocaleString();
  const percent = (part, whole) => whole ? Math.round(part / whole * 100) + '%' : '0%';

  // ask() opens the one dialog. `run` gets the field values; its error stays in the dialog.
  function ask({title, text, fields, action, danger, run}){
    const inputs = {};
    $('dialogtitle').textContent = title;
    $('dialogtext').textContent = text || ''; $('dialogtext').hidden = !text;
    $('dialogerror').hidden = true;
    $('dialogfields').replaceChildren(...(fields || []).map(field => {
      let input;
      if(field.options){
        input = node('select', null, ...field.options.map(([value, label]) => new Option(label, value)));
      }else input = node(field.long ? 'textarea' : 'input', {maxLength:field.max || 80, autocomplete:'off'});
      input.value = field.value || '';
      inputs[field.name] = input;
      return node('label', null, field.label + ' ', input);
    }));
    $('dialogok').textContent = action; $('dialogok').className = 'button' + (danger ? ' danger' : '');
    $('dialogform').onsubmit = async event => {
      event.preventDefault();
      if($('dialogok').disabled) return;
      $('dialogok').disabled = true;
      try{
        await run(Object.fromEntries(Object.entries(inputs).map(([name, input]) => [name, input.value])));
        $('dialog').close();
      }catch(error){ $('dialogerror').textContent = error.message; $('dialogerror').hidden = false; }
      finally{ $('dialogok').disabled = false; }
    };
    $('dialog').showModal();
  }

  const COLOURS = ['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4','#008300','#4a3aa7','#e34948'];
  // Categories keep their colour on every view. `index` is the place in the dataset's category list.
  const colour = index => COLOURS[Math.max(0, index) % COLOURS.length];

  // Camera file names differ at the end, so long ones keep their end. The full name belongs in a tooltip.
  function short(name, length){
    const plain = name.replace(/\.rf\.[0-9a-z]+(?=[-.])/i, '');
    return plain.length > length ? '…' + plain.slice(1 - length) : plain;
  }

  const platform = {$, say, colour, short, call, send, post, node, row, button, number, meter, words, when, count, percent, ask,
    project:null, canEdit:false, isAdmin:false,
    view(name, view){ views[name] = view; },
    go(hash){ if(location.hash === '#' + hash) route(); else location.hash = hash; }};

  let signedIn = false, shown = '#dashboard', active = null;
  // A view can finish saving in leave(). It returns false to stay.
  const mayLeave = async () => !active || !active.leave || active.leave();
  async function route(){
    if(!signedIn) return;
    if(location.hash !== shown && !(await mayLeave())){ window.history.replaceState(null, '', shown || '#dashboard'); return; }
    const [name, ...parts] = location.hash.slice(1).split('/');
    const current = views[name] ? name : 'dashboard', view = views[current];
    shown = location.hash;
    document.querySelectorAll('nav a[data-view]').forEach(link => {
      if(link.dataset.view === (view.under || current)) link.setAttribute('aria-current', 'page'); else link.removeAttribute('aria-current');
    });
    const blocked = view.needsProject && !platform.project;
    $('noproject').hidden = !blocked;
    Object.keys(views).forEach(key => { $('view-' + key).hidden = blocked || key !== current; });
    active = blocked ? null : view;
    const flow = platform.flow.show(current, parts);
    if(blocked) return;
    if(view.ofDataset) await flow;  // These pages show the current dataset and its state.
    try{ await view.show(...(parts.length ? parts.map(decodeURIComponent) : [''])); }
    catch(error){ say(error.message, true); }
  }
  const busy = () => Object.values(views).some(view => view.busy && view.busy());

  async function start(){
    const me = await fetch('/auth/me').then(response => response.json()).catch(() => ({}));
    if(!me.authenticated){ $('signin').hidden = false; $('signinname').focus(); return; }
    signedIn = true;
    platform.canEdit = !!me.can_edit; platform.isAdmin = me.role === 'admin';
    $('user').textContent = me.username;
    document.querySelectorAll('.edit').forEach(item => { item.hidden = !platform.canEdit; });
    await loadProject();
    route();
  }
  async function loadProject(){
    try{
      // 409 means this browser session has no open project.
      const [projects, probe] = await Promise.all([call('/projects'), fetch('/annotation/imports')]);
      platform.project = probe.ok ? (await probe.json()).project : null;
      $('project').replaceChildren(new Option('Choose a project', ''), ...projects.projects.map(item => new Option(item.name, item.projectId)));
      $('project').value = platform.project ? platform.project.projectId : '';
    }catch(error){ say(error.message, true); }
  }
  platform.loadProject = loadProject;

  document.addEventListener('DOMContentLoaded', () => {
    $('project').onchange = async event => {
      const chosen = event.target.value;
      if(busy()){ $('project').value = platform.project ? platform.project.projectId : ''; say('Wait for the upload to finish before changing the project.', true); return; }
      if(!chosen){ $('project').value = platform.project ? platform.project.projectId : ''; return; }
      if(!(await mayLeave())){ $('project').value = platform.project ? platform.project.projectId : ''; return; }
      active = null;
      say('');
      try{ await post('/projects/open', {projectId:chosen}); }
      catch(error){ say(error.message, true); }
      await loadProject();
      // A dataset page of the previous project does not exist in this one.
      platform.go(/^#(dataset|auto)\//.test(location.hash) ? (location.hash.startsWith('#auto') ? 'auto' : 'datasets') : location.hash.startsWith('#run/') ? 'training' : /^#(model|evaluation)\//.test(location.hash) ? 'models' : (location.hash.slice(1).split('/')[0] || 'dashboard'));
    };
    // The browser may have filled in a password that belongs to another account.
    $('signinname').onchange = () => { $('signinpassword').value = ''; $('signinpassword').focus(); };
    $('signinform').onsubmit = async event => {
      event.preventDefault();
      say('');
      try{ await post('/auth/login', {username:$('signinname').value, password:$('signinpassword').value}); }
      catch(error){ say(error.message, true); return; }
      finally{ $('signinpassword').value = ''; }
      $('signin').hidden = true;
      await start();
    };
    $('projectcreate').onclick = () => ask({title:'Create project', action:'Create project', fields:[{name:'name', label:'Name', value:''}],
      run: async values => {
        const made = (await post('/projects', {name:values.name})).project;
        await post('/projects/open', {projectId:made.projectId});
        await loadProject();
        platform.go('import');
      }});
    $('dialogcancel').onclick = () => $('dialog').close();
    window.addEventListener('hashchange', () => { if(location.hash !== shown) say(''); route(); });
    start();
  });
  return platform;
})();
