const { app, BrowserWindow } = require('electron');
const path = require('path');
const { PythonShell } = require('python-shell');

function createWindow() {
    const mainWindow = new BrowserWindow({
        width: 1280,
        height: 800,
        title: "AI FIRST Browser",
        webPreferences: {
            // This is the most important line. It enables the <webview> tag.
            webviewTag: true,
            // These are required for the webview to function correctly.
            nodeIntegration: false,
            contextIsolation: true,
            preload: path.join(__dirname, 'preload.js')
        }
    });
    mainWindow.loadFile('frontend/index.html');
}

app.on('ready', () => {
    // Start the Python backend. This part is working correctly.
    new PythonShell('./backend/main.py', {
        pythonPath: process.platform === 'win32' ? './backend/venv/Scripts/python.exe' : './backend/venv/bin/python',
    });
    createWindow();
});

app.on('will-quit', () => {
    // This logic is simple and correct.
    PythonShell.kill();
});