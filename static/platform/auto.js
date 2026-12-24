'use strict';
// Auto annotate: SAM2 learns from the samples a person annotated and drafts the other photos.
(function(){
  const {$, say, call, post, node, number, count, ask} = Platform;
  const REASON = {not_similar:'Looks like none of your samples', unreadable:'The file could not be read'};
  const plural = (total, one, many) => count(total) + ' ' + (total === 1 ? one : many);
  let info = null, timer = null, wasRunning = false;
  const fail = error => say(error.message, true);
  const url = path => '/annotation/datasets/' + encodeURIComponent(info.dataset.dataset_id) + '/auto' + (path || '');
  const running = () => !!info.job && ['queued','running'].includes(info.job.status);

  async function show(datasetId){
    clearTimeout(timer);
    $('autonone').hidden = !!datasetId; $('autobody').hidden = true;
    if(!datasetId){
      const known = Platform.flow.dataset;
      if(known) Platform.go('auto/' + known.dataset_id);
      return;
    }
    wasRunning = false;
    paint((await call('/annotation/datasets/' + encodeURIComponent(datasetId) + '/auto')).auto);
    $('autobody').hidden = false;
  }
  async function poll(){
    const id = info.dataset.dataset_id;
    try{
      const next = (await call(url())).auto;
      if($('view-auto').hidden || info.dataset.dataset_id !== id) return;
      paint(next);
    }catch(error){ fail(error); if(!$('view-auto').hidden) timer = setTimeout(poll, 4000); }
  }
  function paint(next){
    clearTimeout(timer);
    info = next;
    const id = info.dataset.dataset_id, enough = info.samples >= info.minimum, busy = running(), edit = Platform.canEdit && info.dataset.status === 'active';
    const share = Math.min(info.samples, info.goal);
    $('autosamples').textContent = count(info.samples) + (info.samples > info.goal ? ' samples' : ' of ' + count(info.goal) + ' samples');
    $('autosamplebar').max = info.goal || 1; $('autosamplebar').value = share;
    $('autosampletext').textContent = !info.images ? 'This dataset has no photos yet.' : !enough ? 'Annotate at least ' + info.minimum + ' photos by hand. ' + info.goal + ' give a better result.'
      : info.samples < info.goal ? 'You can start now. More samples find more parts, above all when the photos show several sides or missing parts.' : 'Enough samples to start.';
    $('autoimported').hidden = !info.imported_drafts;
    $('autoimported').textContent = plural(info.imported_drafts, 'photo has', 'photos have') + ' imported annotations that nobody accepted yet. They count as samples once you accept them in the review.';
    $('autosample').hidden = !(edit && info.next_sample) || busy;
    $('autosample').href = '#studio/' + id + '/' + (info.next_sample || '') + '/';
    $('autosample').className = 'button' + (info.samples >= info.goal ? ' quiet' : '');

    const total = info.remaining + ($('autorepeat').checked ? info.repeatable : 0);
    $('autorunform').hidden = busy;
    $('autotext').textContent = !info.available ? info.problem : info.remaining ? plural(info.remaining, 'photo has', 'photos have') + ' no annotations yet.' : info.images ? 'Every photo has annotations.' : '';
    $('autorepeatlabel').hidden = !info.repeatable; $('autorepeattext').textContent = ' Also redo ' + plural(info.repeatable, 'photo', 'photos') + ' that SAM2 annotated before and nobody changed';
    $('autostart').hidden = !edit; $('autostart').disabled = !enough || !info.available || !total;
    $('autostart').textContent = total ? 'Annotate ' + plural(total, 'photo', 'photos') : 'Annotate';
    $('autostart').className = 'button' + (info.samples >= info.goal ? '' : ' quiet');
    paintJob(busy, edit, id);
    if(wasRunning && !busy) Platform.flow.refresh();
    wasRunning = busy;
    if(busy) timer = setTimeout(poll, 1000);
  }
  function paintJob(busy, edit, id){
    const job = info.job, done = job && job.summary;
    $('autorunning').hidden = !busy;
    if(busy){
      const progress = job.progress;
      $('autophase').textContent = job.note || (job.status === 'queued' ? 'Waiting for its turn.' : count(progress.done) + ' of ' + plural(progress.total, 'photo', 'photos') + ' done');
      if(job.note || job.status === 'queued') $('autobar').removeAttribute('value'); else { $('autobar').max = progress.total || 1; $('autobar').value = progress.done; }
      $('autostop').hidden = !edit;
    }
    $('autoerror').hidden = busy || !(job && (job.error || job.status === 'interrupted'));
    $('autoerror').textContent = job ? job.error || 'The application was restarted while SAM2 worked. Finished photos are saved. Start again for the others.' : '';
    $('autoresult').hidden = busy || !done;
    if($('autoresult').hidden) return;
    $('autoresulttitle').textContent = job.status === 'cancelled' ? 'Stopped. Finished photos are saved' : 'Last result';
    $('autonumbers').replaceChildren(number('Photos annotated', count(done.images), 'from ' + plural(done.samples, 'sample', 'samples')), number('Annotations', count(done.annotations), 'all wait for your review'),
      number('SAM2 was not sure', count(done.unsure), done.unsure ? 'on ' + plural(done.unsure_images, 'photo', 'photos') + ', marked as needs correction' : ''),
      number('Left empty', count(done.not_similar + done.unreadable), done.not_similar ? 'not similar to any sample' : ''));
    $('autoleft').hidden = !done.files.length;
    $('autofiles').replaceChildren(...done.files.map(item => node('li', null, node('a', {href:'#studio/' + id + '/' + item.image_id + '/'}, Platform.short(item.filename, 60)), ' ' + REASON[item.reason] + '.')));
    $('autoreview').hidden = !done.images; $('autoreview').href = '#review/' + id;
    $('autounsure').hidden = !done.unsure; $('autounsure').href = '#studio/' + id + '//correction';
  }
  const act = async (path, body) => { try{ say(''); paint((await post(url(path), body)).auto); Platform.flow.refresh(); } catch(error){ fail(error); await poll(); } };

  Platform.view('auto', {needsProject:true, ofDataset:true, show:show});
  $('autorepeat').onchange = () => paint(info);
  $('autorunform').onsubmit = event => { event.preventDefault(); if(!$('autostart').disabled){ $('autostart').disabled = true; act('', {confirm:true, repeat:$('autorepeat').checked && info.repeatable > 0}); } };
  $('autostop').onclick = () => ask({title:'Stop SAM2?', action:'Stop', text:'Photos that are finished keep their annotations. You can start again for the others.', run: async () => act('/cancel')});
})();
