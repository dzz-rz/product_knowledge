(() => {
  "use strict";

  // ========== 配置 ==========
  // 后端地址（FastAPI，默认 8000 端口）
  const BACKEND_URL = "http://127.0.0.1:8000";

  // 后端 ingest 图节点实际发出的 node 名（顺序即页面展示顺序）
  const INGEST_STEPS = [
    { key: "minio_upload_pdf", label: "上传 PDF 到文件存储" },
    { key: "md_convert_pdf", label: "PDF 转 Markdown" },
    { key: "md_process_images", label: "处理文档图片" },
    { key: "md_split_chunks", label: "按标题切分文本块" },
    { key: "chunk_extract_products", label: "识别文本块中的产品" },
    { key: "parallel_start", label: "启动并行写入任务" },
    { key: "vector_store_insert", label: "写入向量数据库" },
    { key: "kg_ingest", label: "构建知识图谱" },
  ];
  const PARALLEL_START_INDEX = 5;

  const STATUS_TEXT = {
    waiting: "等待中",
    running: "进行中",
    success: "已完成",
    failed: "失败",
  };

  // ========== DOM ==========
  const $ = (selector) => document.querySelector(selector);

  const dropzone = $("#dropzone");
  const fileInput = $("#file-input");
  const fileMeta = $("#file-meta");
  const fileNameEl = $("#file-name");
  const fileSizeEl = $("#file-size");
  const progressPanel = $("#progress-panel");
  const nodeList = $("#node-list");
  const progressCount = $("#progress-count");
  const uploadResult = $("#upload-result");

  const messagesEl = $("#messages");
  const chatEmpty = $("#chat-empty");
  const composer = $("#composer");
  const questionInput = $("#question-input");
  const sendBtn = $("#send-btn");

  const navButtons = Array.from(document.querySelectorAll(".nav-btn"));

  // ========== 通用：SSE 解析 ==========
  function parseSSEBlock(block) {
    let event = "message";
    const dataLines = [];

    for (const line of block.split("\n")) {
      if (!line || line.startsWith(":")) continue;
      const colon = line.indexOf(":");
      const field = colon === -1 ? line : line.slice(0, colon);
      let value = colon === -1 ? "" : line.slice(colon + 1);
      if (value.startsWith(" ")) value = value.slice(1);

      if (field === "event") event = value;
      else if (field === "data") dataLines.push(value);
    }

    const raw = dataLines.join("\n");
    // 后端事件名带引号，例如 'step' / "done"，统一去掉
    event = event.replace(/^['"]+|['"]+$/g, "").trim();

    let data = raw;
    if (raw !== "") {
      try {
        data = JSON.parse(raw);
      } catch {
        data = raw;
      }
    }

    return { event, data, raw };
  }

  /**
   * 用 fetch 读取 SSE 流（EventSource 不支持 POST）。
   * @param {string} url
   * @param {RequestInit} options
   * @param {(evt: {event: string, data: any}) => void} onEvent
   */
  async function streamSSE(url, options, onEvent) {
    const response = await fetch(url, options);

    if (!response.ok) {
      let detail = "";
      try {
        detail = (await response.text()).slice(0, 300);
      } catch {
        /* ignore */
      }
      throw new Error(
        `请求失败（HTTP ${response.status}）${detail ? "：" + detail : ""}`
      );
    }
    if (!response.body) {
      throw new Error("当前浏览器不支持流式响应");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const handleBlock = (block) => {
      if (!block.trim()) return;
      onEvent(parseSSEBlock(block));
    };

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

      let separator;
      while ((separator = buffer.indexOf("\n\n")) !== -1) {
        const block = buffer.slice(0, separator);
        buffer = buffer.slice(separator + 2);
        handleBlock(block);
      }
    }

    buffer += decoder.decode();
    handleBlock(buffer);
  }

  function friendlyError(error) {
    if (!error) return "";
    if (error.name === "AbortError") return "";
    if (error instanceof TypeError) {
      return `无法连接后端服务（${BACKEND_URL}），请确认后端已启动并允许跨域`;
    }
    return error.message || String(error);
  }

  // ========== 上传页 ==========
  const nodeViews = new Map();

  function buildNodeRows() {
    INGEST_STEPS.forEach((step) => {
      const row = document.createElement("li");
      row.className = "node-row";
      row.dataset.key = step.key;

      const head = document.createElement("div");
      head.className = "node-head";

      const label = document.createElement("span");
      label.className = "node-label";

      const indicator = document.createElement("span");
      indicator.className = "node-indicator";

      const labelText = document.createElement("span");
      labelText.textContent = step.label;

      label.append(indicator, labelText);

      const status = document.createElement("span");
      status.className = "node-status";
      status.textContent = STATUS_TEXT.waiting;

      head.append(label, status);

      const track = document.createElement("div");
      track.className = "node-track";

      const fill = document.createElement("div");
      fill.className = "node-fill";
      track.append(fill);

      const errorEl = document.createElement("p");
      errorEl.className = "node-error hidden";
      errorEl.hidden = true;

      row.append(head, track, errorEl);
      nodeList.append(row);

      nodeViews.set(step.key, {
        row,
        fill,
        statusEl: status,
        errorEl,
        status: "waiting",
      });
    });
  }

  function resetNodeRows() {
    nodeViews.forEach((view) => {
      view.status = "waiting";
      view.row.classList.remove("is-running", "is-success", "is-failed");
      view.fill.style.width = "0%";
      view.statusEl.textContent = STATUS_TEXT.waiting;
      view.errorEl.classList.add("hidden");
      view.errorEl.hidden = true;
      view.errorEl.textContent = "";
    });
    updateProgressCount();
  }

  function updateProgressCount() {
    let settled = 0;
    nodeViews.forEach((view) => {
      if (view.status === "success" || view.status === "failed") settled += 1;
    });
    progressCount.textContent = `${settled} / ${INGEST_STEPS.length}`;
  }

  function setNodeStatus(key, status, error) {
    const view = nodeViews.get(key);
    if (!view) return;
    if (!["running", "success", "failed"].includes(status)) return;

    // 已经结束的节点不被迟到的 running 事件回退
    if (
      (view.status === "success" || view.status === "failed") &&
      status === "running"
    ) {
      return;
    }

    view.status = status;
    view.row.classList.remove("is-running", "is-success", "is-failed");
    view.row.classList.add(`is-${status}`);
    view.statusEl.textContent = STATUS_TEXT[status];

    if (status === "success") {
      view.fill.style.width = "100%";
      view.errorEl.classList.add("hidden");
      view.errorEl.hidden = true;
    } else if (status === "failed") {
      view.fill.style.width = "100%";
      view.errorEl.textContent = error || "该节点执行失败";
      view.errorEl.classList.remove("hidden");
      view.errorEl.hidden = false;
    } else {
      view.fill.style.width = "38%";
    }

    updateProgressCount();
  }

  /**
   * 有些节点只发 running 不发 success（例如 minio_upload_pdf）。
   * 后续节点开始时，把此前仍在 running 的顺序节点补成 success。
   */
  function completePreviousNodes(currentIndex) {
    const limit =
      currentIndex <= PARALLEL_START_INDEX
        ? currentIndex - 1
        : PARALLEL_START_INDEX;

    for (let i = 0; i <= limit; i += 1) {
      const view = nodeViews.get(INGEST_STEPS[i].key);
      if (view && view.status === "running") {
        setNodeStatus(INGEST_STEPS[i].key, "success");
      }
    }
  }

  function handleIngestStep(data) {
    if (!data || typeof data !== "object" || !data.node) return;
    const index = INGEST_STEPS.findIndex((step) => step.key === data.node);
    if (
      index !== -1 &&
      ["running", "success", "failed"].includes(data.status)
    ) {
      completePreviousNodes(index);
    }
    setNodeStatus(data.node, data.status, data.error);
  }

  function handleIngestDone(data) {
    nodeViews.forEach((view) => {
      if (view.status !== "failed") {
        view.status = "success";
        view.row.classList.remove("is-running", "is-success", "is-failed");
        view.row.classList.add("is-success");
        view.fill.style.width = "100%";
        view.statusEl.textContent = STATUS_TEXT.success;
        view.errorEl.classList.add("hidden");
        view.errorEl.hidden = true;
      }
    });
    updateProgressCount();
    const fileName = data && typeof data === "object" ? data.file_name : "";
    showUploadResult("success", "已成功上传", fileName);
  }

  function showUploadResult(kind, message, detail) {
    uploadResult.className = `banner ${kind}`;
    uploadResult.replaceChildren();

    const icon = document.createElement("span");
    icon.textContent = kind === "success" ? "✅" : "⚠️";

    const main = document.createElement("span");
    main.className = "banner-file";
    main.textContent = message;

    uploadResult.append(icon, main);

    if (detail) {
      const extra = document.createElement("span");
      extra.className = "banner-detail";
      extra.textContent = detail;
      uploadResult.append(extra);
    }

    // 结果条在进度列表下方，完成后把它滚进视野
    requestAnimationFrame(() => {
      uploadResult.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  }

  function hideUploadResult() {
    uploadResult.className = "banner hidden";
    uploadResult.replaceChildren();
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "0 KB";
    const units = ["B", "KB", "MB", "GB"];
    let value = bytes;
    let unitIndex = 0;
    while (value >= 1024 && unitIndex < units.length - 1) {
      value /= 1024;
      unitIndex += 1;
    }
    return `${value.toFixed(unitIndex === 0 ? 0 : 1)} ${units[unitIndex]}`;
  }

  let uploadAbort = null;

  async function startUpload(file) {
    if (!file) return;
    const isPdf =
      file.type === "application/pdf" || /\.pdf$/i.test(file.name || "");
    if (!isPdf) {
      showUploadResult("error", "上传失败", "只支持 PDF 文件");
      return;
    }

    if (uploadAbort) uploadAbort.abort();
    const controller = new AbortController();
    uploadAbort = controller;
    const signal = controller.signal;

    // 重置界面
    resetNodeRows();
    hideUploadResult();
    fileNameEl.textContent = file.name || "未命名.pdf";
    fileSizeEl.textContent = formatBytes(file.size);
    fileMeta.classList.remove("hidden");
    progressPanel.classList.remove("hidden");
    uploadResult.classList.add("hidden");

    const formData = new FormData();
    formData.append("file", file);

    let settled = false;

    try {
      await streamSSE(
        `${BACKEND_URL}/ingest/upload`,
        { method: "POST", body: formData, signal },
        ({ event, data }) => {
          if (event === "step") {
            handleIngestStep(data);
            if (data && data.status === "failed") {
              settled = true;
              showUploadResult(
                "error",
                "解析失败",
                data.error || `${data.node} 节点执行失败`
              );
            }
          } else if (event === "done") {
            settled = true;
            handleIngestDone(data);
          } else if (event === "error") {
            settled = true;
            const message =
              data && typeof data === "object" ? data.message : String(data);
            showUploadResult("error", "上传失败", message || "后端处理出错");
          }
        }
      );

      if (!settled && !signal.aborted) {
        showUploadResult("error", "上传失败", "连接已结束，但没有收到完成事件");
      }
    } catch (error) {
      if (!signal.aborted) {
        const message = friendlyError(error);
        if (message) showUploadResult("error", "上传失败", message);
      }
    }
  }

  buildNodeRows();
  resetNodeRows();

  function pickFile() {
    fileInput.click();
  }

  dropzone.addEventListener("click", pickFile);
  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      pickFile();
    }
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    if (file) startUpload(file);
    fileInput.value = "";
  });

  ["dragenter", "dragover"].forEach((name) => {
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "dragend"].forEach((name) => {
    dropzone.addEventListener(name, () => dropzone.classList.remove("dragover"));
  });

  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropzone.classList.remove("dragover");
    const file = event.dataTransfer && event.dataTransfer.files[0];
    if (file) startUpload(file);
  });

  // 防止把文件拖到页面其他位置时浏览器直接打开 PDF
  ["dragover", "drop"].forEach((name) => {
    document.addEventListener(name, (event) => {
      if (!dropzone.contains(event.target)) event.preventDefault();
    });
  });

  // ========== 问答页 ==========
  const generateThreadId = () => {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID().replace(/-/g, "");
    }
    return `web-${Date.now()}-${Math.random().toString(16).slice(2)}`;
  };

  const threadId = generateThreadId();
  let chatBusy = false;

  function removeEmptyState() {
    if (chatEmpty && chatEmpty.parentNode) chatEmpty.remove();
  }

  function scrollToBottom() {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function nearBottom() {
    return (
      messagesEl.scrollHeight - messagesEl.scrollTop - messagesEl.clientHeight <
      90
    );
  }

  // ========== 回答渲染 ==========
  // 后端回答是 Markdown（含图片 ![](url) 与链接 [](url)），这里做最小渲染：
  // 先转义 HTML，再只放行 http(s) 与站内路径，避免 LLM 输出注入脚本。
  function escapeHtml(text) {
    return text
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeUrl(raw) {
    const url = (raw || "").trim();
    if (/^https?:\/\//i.test(url)) return url;
    if (url.startsWith("/")) return url;
    return "";
  }

  function renderAnswer(el, text) {
    let html = escapeHtml(text).replace(/\r\n?/g, "\n");

    // 先占位存放已生成的标签，避免后面的 **粗体** 规则改坏
    // 图片描述里的 alt 文本（VLM 生成的图解常带 **）
    const stashed = [];
    const stash = (snippet) => {
      const token = `\u0000M${stashed.length}\u0000`;
      stashed.push(snippet);
      return token;
    };

    // 图片：![描述](url)
    html = html.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, (match, alt, url) => {
      const safe = safeUrl(url);
      if (!safe) return match;
      return stash(
        `<img class="answer-image" src="${safe}" alt="${alt}" loading="lazy" referrerpolicy="no-referrer">`
      );
    });

    // 链接：[文本](url)，跳过已处理成图片的 ![...]
    html = html.replace(
      /(^|[^!])\[([^\]]+)\]\(([^)\s]+)\)/g,
      (match, prefix, label, url) => {
        const safe = safeUrl(url);
        if (!safe) return match;
        return prefix + stash(
          `<a class="answer-link" href="${safe}" target="_blank" rel="noopener noreferrer">${label}</a>`
        );
      }
    );

    // 粗体
    html = html.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    // 换行
    html = html.replace(/\n/g, "<br>");
    // 还原图片/链接标签
    html = html.replace(/\u0000M(\d+)\u0000/g, (match, index) => stashed[Number(index)]);

    el.classList.add("is-markdown");
    el.innerHTML = html;
  }

  function addBubble(role) {
    removeEmptyState();

    const row = document.createElement("div");
    row.className = `msg-row ${role}`;

    const bubble = document.createElement("div");
    bubble.className = "bubble";

    const text = document.createElement("div");
    text.className = "bubble-text";

    bubble.append(text);
    row.append(bubble);
    messagesEl.append(row);
    scrollToBottom();

    return { row, bubble, text };
  }

  function createTypingIndicator() {
    const typing = document.createElement("div");
    typing.className = "typing";
    for (let i = 0; i < 3; i += 1) {
      typing.append(document.createElement("span"));
    }
    return typing;
  }

  function renderSources(bubble, sources) {
    if (!Array.isArray(sources) || sources.length === 0) return;
    if (bubble.querySelector(".sources")) return;

    const box = document.createElement("div");
    box.className = "sources";

    const label = document.createElement("span");
    label.className = "sources-label";
    label.textContent = "来源：";
    box.append(label);

    sources.forEach((source, index) => {
      if (!source) return;
      if (index > 0) {
        box.append(document.createTextNode(" · "));
      }

      const title =
        (typeof source === "object" && (source.title || source.url)) ||
        String(source);
      const url =
        typeof source === "object" && typeof source.url === "string"
          ? source.url
          : "";

      if (/^https?:\/\//i.test(url)) {
        const link = document.createElement("a");
        link.className = "source-link";
        link.href = url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = title;
        box.append(link);
      } else {
        const span = document.createElement("span");
        span.className = "source-text";
        span.textContent = title;
        box.append(span);
      }
    });

    bubble.append(box);
  }

  async function sendQuestion(question) {
    const userBubble = addBubble("user");
    userBubble.text.textContent = question;

    const aiBubble = addBubble("ai");
    const typing = createTypingIndicator();
    aiBubble.bubble.append(typing);

    let answer = "";
    let hasDelta = false;
    let errored = false;

    chatBusy = true;
    sendBtn.disabled = true;

    try {
      await streamSSE(
        `${BACKEND_URL}/query`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question, thread_id: threadId }),
        },
        ({ event, data }) => {
          if (event === "answer_delta") {
            if (typing.parentNode) typing.remove();
            if (typeof data !== "string") return;
            hasDelta = true;
            const shouldStick = nearBottom();
            answer += data;
            renderAnswer(aiBubble.text, answer);
            if (shouldStick) scrollToBottom();
          } else if (event === "source") {
            renderSources(aiBubble.bubble, data);
          } else if (event === "error") {
            errored = true;
            if (typing.parentNode) typing.remove();
            const message =
              data && typeof data === "object"
                ? data.message || JSON.stringify(data)
                : String(data);
            const detail = message || "问答失败";
            if (answer) {
              answer += `\n\n[出错] ${detail}`;
              renderAnswer(aiBubble.text, answer);
            } else {
              aiBubble.text.textContent = detail;
            }
            aiBubble.text.classList.add("is-error");
            scrollToBottom();
          }
        }
      );

      if (typing.parentNode) typing.remove();

      if (!hasDelta && !errored) {
        aiBubble.text.textContent = "没有收到回答，请确认后端服务正常。";
        aiBubble.text.classList.add("is-muted");
      }
    } catch (error) {
      if (typing.parentNode) typing.remove();
      aiBubble.text.textContent = friendlyError(error) || "请求已取消";
      aiBubble.text.classList.add("is-error");
    } finally {
      chatBusy = false;
      sendBtn.disabled = false;
      scrollToBottom();
      const chatView = document.querySelector("#view-chat");
      if (chatView && chatView.classList.contains("active")) {
        questionInput.focus();
      }
    }
  }

  function resizeInput() {
    questionInput.style.height = "auto";
    questionInput.style.height = `${Math.min(questionInput.scrollHeight, 132)}px`;
  }

  composer.addEventListener("submit", (event) => {
    event.preventDefault();
    const question = questionInput.value.trim();
    if (!question || chatBusy) return;

    questionInput.value = "";
    resizeInput();
    sendQuestion(question);
  });

  questionInput.addEventListener("input", resizeInput);

  questionInput.addEventListener("keydown", (event) => {
    if (
      event.key === "Enter" &&
      !event.shiftKey &&
      !event.isComposing &&
      !chatBusy
    ) {
      event.preventDefault();
      composer.requestSubmit();
    }
  });

  // ========== 页面切换 ==========
  function switchView(name) {
    document.querySelectorAll(".view").forEach((view) => {
      view.classList.toggle("active", view.id === `view-${name}`);
    });
    navButtons.forEach((button) => {
      button.classList.toggle("active", button.dataset.view === name);
    });

    if (name === "chat") {
      requestAnimationFrame(scrollToBottom);
    }
  }

  navButtons.forEach((button) => {
    button.addEventListener("click", () => switchView(button.dataset.view));
  });
})();
