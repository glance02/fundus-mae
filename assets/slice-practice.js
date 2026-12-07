const form = document.querySelector("#slice-practice");
const feedback = form.querySelector("output");
const targetPixels = document.querySelectorAll(".pixel-grid [data-target]");

form.addEventListener("submit", (event) => {
  event.preventDefault();

  const values = form.elements.namedItem("values").value.trim().split(/[\s,，、]+/).join(" ");
  const shapeCorrect = form.elements.namedItem("shape").value === "1,2,2";
  const valuesCorrect = values === "2 3 6 7";
  const correct = shapeCorrect && valuesCorrect;

  for (const pixel of targetPixels) {
    pixel.classList.toggle("is-selected", correct);
  }

  feedback.dataset.status = correct ? "correct" : "retry";
  if (correct) {
    feedback.textContent = "正确。绿色格子是切出的区域，形状是 [1, 2, 2]。";
  } else if (!shapeCorrect) {
    feedback.textContent = "再数一数通道、行和列。保留所有通道时，通道轴还在。";
  } else {
    feedback.textContent = "形状正确。先读第 0 行的两列，再读第 1 行的两列。";
  }
});

const batchForm = document.querySelector("#batch-practice");
const batchFeedback = batchForm.querySelector("output");

batchForm.addEventListener("submit", (event) => {
  event.preventDefault();

  const shape = batchForm.elements.namedItem("shape").value;
  batchFeedback.dataset.status = shape === "3,16,16" ? "correct" : "retry";

  if (shape === "3,16,16") {
    batchFeedback.textContent = "正确。batch[1, :, 0:16, 0:16] 用整数选中第 2 张图，剩下通道、行和列三个轴。";
  } else if (shape === "8,16,16") {
    batchFeedback.textContent = "第 2 张图用整数索引 1 取出，批次轴会消失。还有多少个颜色通道？";
  } else {
    batchFeedback.textContent = "切片保留各轴的相对顺序。原张量的颜色通道在行和列之前。";
  }
});
