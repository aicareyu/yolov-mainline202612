'use strict';
// The signed-in user's own account: change the password, or sign out.
(function(){
  const {$, say, post} = Platform;
  Platform.view('account', {show:() => { $('passwordform').reset(); $('accountname').textContent = $('user').textContent; }});
  $('passwordform').onsubmit = async event => {
    event.preventDefault();
    if($('passwordnew').value !== $('passwordagain').value){ say('The two new passwords are not the same.', true); return; }
    say('');
    $('passwordsave').disabled = true;
    try{
      await post('/auth/password', {current:$('passwordcurrent').value, new:$('passwordnew').value});
      $('passwordform').reset();
      say('Your password was changed. Other computers that use this account must sign in again.');
    }catch(error){ say(error.message, true); }
    finally{ $('passwordsave').disabled = false; }
  };
  $('signout').onclick = async () => {
    try{
      // Only one user can have a project open. It would stay locked for the next one.
      if(Platform.project) await post('/projects/close');
      await post('/auth/logout');
      location.hash = ''; location.reload();
    }catch(error){ say(error.message, true); }
  };
})();
