# DSP Image-Caption Check extension

This local prototype opens in Chrome's side panel, so it stays open while you click back to a webpage to copy its caption. It accepts an image copied to the clipboard (or selected from disk) and a pasted caption. It sends the pair only to `127.0.0.1` on this computer. It does not read page content or send data to an external service.

## Start

1. Extract `exports/DSP-app-Windows.zip` into the project folder as `DSP-app` if it is not already extracted, then run `start_extension_api.bat` from the project root.
2. In Chrome 114 or newer, open `chrome://extensions`, turn on **Developer mode**, choose **Load unpacked**, and select this `browser-extension` folder. If it was already loaded, click its **Reload** button.
3. Click the extension toolbar icon to open the side panel. Click the image area and press Ctrl+V after copying an image. Then click the webpage, copy its caption, return to the side panel, paste the caption, and choose **Check pairing**.

Keep the API command window open. The API uses the frozen L/14 model and may need the checkpoint downloaded on first inference. The existing Streamlit app is separate and can stay open or be closed.

Some websites copy an image link instead of image bytes. In that case, use the image file picker; this prototype does not fetch arbitrary image URLs.

The pasted pair remains in the panel while you switch focus between the page and panel. If you close the side panel itself or reload the extension, paste the pair again.

The extension returns the existing model's screening decision. It does not verify the caption's factual truth, date, place, or source.

