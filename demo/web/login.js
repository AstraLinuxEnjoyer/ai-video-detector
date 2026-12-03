document.getElementById('login-form').onsubmit = async event => {
  event.preventDefault(); const form=event.currentTarget,button=form.querySelector('button'),error=document.getElementById('login-error');button.disabled=true;error.hidden=true;
  try { const response=await fetch('/api/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(Object.fromEntries(new FormData(form)))});const data=await response.json();if(!response.ok)throw new Error(typeof data.detail==='string'?data.detail:'Проверьте логин и пароль');localStorage.removeItem('trace-last-job');location.replace(data.role==='admin'?'/admin':'/'); }
  catch(failure){error.textContent=failure.message;error.hidden=false;button.disabled=false;}
};
