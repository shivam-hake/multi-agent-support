const $ = (selector) => document.querySelector(selector);
const chat = $('#chat');
const events = $('#events');
const approval = $('#approval');
let thread = null; // conversation ID, set by the server

function bubble(text, cls) {
  const div = document.createElement('div');
  div.className = 'bubble ' + cls;
  div.textContent = text; // textContent stops injected HTML from running
  chat.append(div);
  chat.scrollTop = chat.scrollHeight;
}

function setBusy(busy) {
  ['#send', '#yes', '#no', '#new'].forEach((id) => { $(id).disabled = busy; });
}

async function post(url, data, headers = {}) {
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...headers },
    body: JSON.stringify(data),
  });
  const json = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw Error(typeof json.detail === 'string' ? json.detail : 'Request failed');
  }
  return json;
}

async function refreshEvents() {
  if (!thread) return;
  const response = await fetch('/api/events/' + encodeURIComponent(thread));
  const rows = await response.json();
  events.replaceChildren();
  rows.forEach((row) => {
    const div = document.createElement('div');
    div.className = 'event';
    const title = document.createElement('b');
    title.textContent = row.kind;
    const detail = document.createElement('small');
    detail.textContent = JSON.stringify(row.detail);
    div.append(title, detail);
    events.append(div);
  });
}

function render(result) {
  thread = result.thread_id;
  if (result.status === 'approval_required') {
    const info = result.approval;
    approval.classList.remove('hidden');
    $('#approvalText').textContent =
      `Order ${info.order_id} · $${info.amount} · ${info.reason}`;
    bubble('A human reviewer must approve this refund.', 'ai');
  } else {
    approval.classList.add('hidden');
    bubble(result.answer, 'ai');
  }
}

async function send(url, data, headers) {
  setBusy(true);
  try {
    render(await post(url, data, headers));
    await refreshEvents();
  } catch (error) {
    bubble('Error: ' + error.message, 'ai');
  } finally {
    setBusy(false);
  }
}

$('#form').addEventListener('submit', (e) => {
  e.preventDefault();
  const input = $('#question');
  const question = input.value.trim();
  if (!question) return;
  input.value = '';
  bubble(question, 'user');
  send('/api/chat', { question, thread_id: thread });
});

function decide(approved) {
  const password = prompt('Reviewer password');
  if (password === null) return; // Cancel pressed
  send('/api/approve', { thread_id: thread, approved }, { 'X-Approval-Password': password });
}

$('#yes').onclick = () => decide(true);
$('#no').onclick = () => decide(false);

$('#new').onclick = () => {
  thread = null;
  approval.classList.add('hidden');
  chat.replaceChildren();
  events.textContent = 'Agent events will appear here.';
  bubble('New case started. How can I help?', 'ai');
};