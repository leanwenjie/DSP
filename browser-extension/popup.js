const imagePaste = document.querySelector('#imagePaste');
const preview = document.querySelector('#preview');
const pasteText = document.querySelector('#pasteText');
const caption = document.querySelector('#caption');
const fileInput = document.querySelector('#file');
const check = document.querySelector('#check');
const status = document.querySelector('#status');
const resultBox = document.querySelector('#result');
let imageData = '';

function setImage(file) {
  if (!file || !file.type.startsWith('image/')) {
    status.textContent = 'Clipboard did not contain image data. Try Copy image or choose a file.';
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    imageData = reader.result;
    preview.src = imageData;
    preview.hidden = false;
    pasteText.hidden = true;
    check.disabled = !caption.value.trim();
    status.textContent = 'Image ready. Paste or enter the caption.';
  };
  reader.readAsDataURL(file);
}

imagePaste.addEventListener('click', () => imagePaste.focus());
document.addEventListener('paste', event => {
  const items = [...(event.clipboardData?.items || [])];
  const image = items.find(item => item.type.startsWith('image/'))?.getAsFile();
  if (image) {
    event.preventDefault();
    setImage(image);
  }
});
fileInput.addEventListener('change', () => setImage(fileInput.files[0]));
caption.addEventListener('input', () => { check.disabled = !imageData || !caption.value.trim(); });

check.addEventListener('click', async () => {
  check.disabled = true;
  resultBox.hidden = true;
  status.textContent = 'Checking locallyâ€¦ first use can take a little longer.';
  try {
    const response = await fetch('http://127.0.0.1:8765/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({image: imageData, caption: caption.value})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Local check failed.');
    resultBox.className = data.flagged ? 'flagged' : '';
    resultBox.textContent = data.flagged
      ? 'Flagged for review. The image and caption may not fit.'
      : 'No mismatch flagged. This does not prove the caption is true.';
    resultBox.hidden = false;
    status.textContent = `Analysis time: ${data.seconds.toFixed(2)} seconds`;
  } catch (error) {
    status.textContent = error.message.includes('Failed to fetch')
      ? 'Cannot reach the local model. Start DSP-app/start_extension_api.bat and try again.'
      : error.message;
  } finally {
    check.disabled = !imageData || !caption.value.trim();
  }
});

