import NN from "./NN.mjs";
import { loadCompressedJson } from "./decompress.mjs";
import parseData from "./parseData.mjs";
import sample from "./sample.mjs";

const canvas = document.getElementById("draw-canvas");
const ctx = canvas.getContext("2d");
const clearBtn = document.getElementById("clear-btn");
const predictionEl = document.getElementById("prediction");

// Create reconstruction preview canvas
const reconCanvas = document.createElement("canvas");
reconCanvas.width = 280; // upscale from 28×28
reconCanvas.height = 280;
document.body.appendChild(reconCanvas);
const reconCtx = reconCanvas.getContext("2d");

// Build autoencoder
const nn = new NN([784, 128, 32, 128, 784]);

// Load & train
predictionEl.innerHTML = `Loading 16MB of Data...`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const data = await loadCompressedJson("mnist_handwritten_train.json.gz");
top.data = data;
parseData(data);
predictionEl.innerHTML = `Data Loaded. Training...`;
await sleep(200);

let epochs = 100;
for (let i = 0; i < epochs; i++) {
    let [batchX, batchY] = sample(data, 128);
    batchY = batchX;
    let loss = nn.train(batchX, batchY, 5, 0.002);
    predictionEl.innerHTML = `Loss: ${loss.toFixed(4)}, Epoch: ${i + 1}/${epochs}`;
    await sleep(1);
}

// Drawing state
let drawing = false;
ctx.lineWidth = 20;
ctx.lineCap = "round";
ctx.strokeStyle = "black";

// Mouse events
canvas.addEventListener("mousedown", startDraw);
canvas.addEventListener("mousemove", draw);
canvas.addEventListener("mouseup", stopDraw);
canvas.addEventListener("mouseleave", stopDraw);

// Touch events
canvas.addEventListener("touchstart", (e) => startDraw(e.touches[0]));
canvas.addEventListener("touchmove", (e) => {
    draw(e.touches[0]);
    e.preventDefault();
});
canvas.addEventListener("touchend", stopDraw);

function startDraw(e) {
    drawing = true;
    ctx.beginPath();
    ctx.moveTo(getX(e), getY(e));
}

function draw(e) {
    if (!drawing) return;
    ctx.lineTo(getX(e), getY(e));
    ctx.stroke();
    updateReconstruction(); // live update while drawing
}

function stopDraw() {
    drawing = false;
    ctx.closePath();
}

function getX(e) {
    return e.clientX - canvas.getBoundingClientRect().left;
}

function getY(e) {
    return e.clientY - canvas.getBoundingClientRect().top;
}

// Clear button
clearBtn.addEventListener("click", () => {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    predictionEl.innerHTML = "Prediction: <strong>None</strong>";
    updateReconstruction();
});

// Real-time reconstruction
function updateReconstruction() {
    // Downscale drawing to 28×28
    const smallCanvas = document.createElement("canvas");
    smallCanvas.width = 28;
    smallCanvas.height = 28;
    const smallCtx = smallCanvas.getContext("2d");

    smallCtx.fillStyle = "white";
    smallCtx.fillRect(0, 0, 28, 28);
    smallCtx.drawImage(canvas, 0, 0, 28, 28);

    const imgData = smallCtx.getImageData(0, 0, 28, 28).data;
    const inputArray = new Float32Array(28 * 28);

    for (let i = 0; i < 28 * 28; i++) {
        const r = imgData[i * 4];
        const g = imgData[i * 4 + 1];
        const b = imgData[i * 4 + 2];
        inputArray[i] = 1 - (r + g + b) / (3 * 255);
    }

    // Feed through autoencoder
    const output = nn.feedForward(inputArray);

    // Convert output to ImageData
    const outputImgData = new ImageData(28, 28);
    for (let i = 0; i < 28 * 28; i++) {
        let v = Math.min(Math.max(output[i], 0), 1);
        const color = (1 - v) * 255;
        outputImgData.data[i * 4] = color;
        outputImgData.data[i * 4 + 1] = color;
        outputImgData.data[i * 4 + 2] = color;
        outputImgData.data[i * 4 + 3] = 255;
    }

    // Draw reconstruction scaled up
    const tempCanvas = document.createElement("canvas");
    tempCanvas.width = 28;
    tempCanvas.height = 28;
    tempCanvas.getContext("2d").putImageData(outputImgData, 0, 0);

    reconCtx.imageSmoothingEnabled = false;
    reconCtx.clearRect(0, 0, reconCanvas.width, reconCanvas.height);
    reconCtx.drawImage(tempCanvas, 0, 0, reconCanvas.width, reconCanvas.height);
}

// Optional: update preview at start so it’s blank
updateReconstruction();
