
"use strict";

/* =========================================================
   CHANDURAGSEARCHER — FRONTEND APPLICATION
   Backend: FastAPI
   Chat: LangGraph
   Storage: AWS S3
   Vector search: Qdrant
   ========================================================= */

const API = "";

const state = {
    conversationId: null,
    sending: false,
    uploading: false
};

const $ = (id) => document.getElementById(id);

const elements = {
    heading: $("heading"),
    chatTab: $("chatTab"),
    docsTab: $("docsTab"),
    approvalTab: $("approvalTab"),
    adminTab: $("adminTab"),

    chatView: $("chatView"),
    docsView: $("docsView"),
    approvalView: $("approvalView"),
    adminView: $("adminView"),

    messages: $("messages"),
    question: $("question"),
    chatForm: $("chatForm"),
    newChat: $("newChat"),

    uploadForm: $("uploadForm"),
    file: $("file"),
    fileLabel: $("fileLabel"),
    docs: $("docs"),

    refreshApprovals: $("refreshApprovals"),
    approvalSummary: $("approvalSummary"),
    approvalList: $("approvalList"),

    metrics: $("metrics"),
    guardrailMetrics: $("guardrailMetrics"),

    toast: $("toast")
};

let toastTimer = null;


/* =========================================================
   UTILITIES
   ========================================================= */

function notify(message, type = "info") {
    if (!elements.toast) return;

    elements.toast.textContent = message;
    elements.toast.classList.add("show");

    elements.toast.style.borderLeft =
        type === "error"
            ? "4px solid #ef6464"
            : type === "success"
                ? "4px solid #25c58b"
                : "4px solid #8065fa";

    clearTimeout(toastTimer);

    toastTimer = setTimeout(() => {
        elements.toast.classList.remove("show");
    }, 3500);
}


async function apiRequest(path, options = {}) {
    const response = await fetch(API + path, {
        ...options,
        headers: {
            ...(options.body ? {
                "Content-Type": "application/json"
            } : {}),
            ...(options.headers || {})
        }
    });

    const contentType = response.headers.get("content-type") || "";

    let data = null;

    if (contentType.includes("application/json")) {
        data = await response.json();
    } else {
        data = await response.text();
    }

    if (!response.ok) {
        let message = "Request failed.";

        if (typeof data === "string" && data) {
            message = data;
        } else if (data?.detail) {
            message = Array.isArray(data.detail)
                ? data.detail.map((d) => d.msg).join("; ")
                : data.detail;
        }

        const error = new Error(message);
        error.status = response.status;
        throw error;
    }

    return data;
}


function createElement(tag, className, text) {
    const node = document.createElement(tag);

    if (className) {
        node.className = className;
    }

    if (text !== undefined && text !== null) {
        node.textContent = String(text);
    }

    return node;
}


function formatDate(value) {
    if (!value) return "Date unavailable";

    const date = new Date(value);

    if (Number.isNaN(date.getTime())) {
        return String(value);
    }

    return date.toLocaleString();
}


function statusClass(status) {
    const normalized = String(status || "").toLowerCase();

    const allowed = [
        "ready",
        "pending",
        "processing",
        "failed",
        "approved",
        "rejected"
    ];

    return allowed.includes(normalized) ? normalized : "unknown";
}


function showLoading(container, message) {
    if (!container) return;

    container.replaceChildren(
        createElement("div", "loading-state", message)
    );
}


function showEmpty(container, message) {
    if (!container) return;

    container.replaceChildren(
        createElement("div", "empty-state", message)
    );
}


/* =========================================================
   NAVIGATION
   ========================================================= */

const views = {
    chat: {
        button: elements.chatTab,
        panel: elements.chatView,
        title: "Knowledge Chat"
    },

    documents: {
        button: elements.docsTab,
        panel: elements.docsView,
        title: "Document Library"
    },

    approvals: {
        button: elements.approvalTab,
        panel: elements.approvalView,
        title: "Approvals"
    },

    analytics: {
        button: elements.adminTab,
        panel: elements.adminView,
        title: "Workspace Analytics"
    }
};


function navigate(viewName) {
    const selected = views[viewName];

    if (!selected) return;

    Object.values(views).forEach((view) => {
        view.panel?.classList.add("hidden");
        view.button?.classList.remove("active");
    });

    selected.panel?.classList.remove("hidden");
    selected.button?.classList.add("active");

    if (elements.heading) {
        elements.heading.textContent = selected.title;
    }

    if (viewName === "documents") {
        loadDocuments();
    }

    if (viewName === "approvals") {
        loadApprovals();
    }

    if (viewName === "analytics") {
        loadAnalytics();
    }
}


elements.chatTab?.addEventListener("click", () => navigate("chat"));
elements.docsTab?.addEventListener("click", () => navigate("documents"));
elements.approvalTab?.addEventListener("click", () => navigate("approvals"));
elements.adminTab?.addEventListener("click", () => navigate("analytics"));


/* =========================================================
   CHAT RENDERING
   ========================================================= */

function renderMessage(role, content, sources = [], options = {}) {
    if (!elements.messages) return;

    const isUser = role === "user";

    const wrapper = createElement(
        "article",
        `message ${isUser ? "user-message" : "assistant-message"}`
    );

    const label = createElement(
        "div",
        "message-label",
        isUser ? "YOU" : "CHANDURAG AI"
    );

    const body = createElement("div", "message-content");

    // Never inject model output as HTML.
    body.textContent = String(content || "");

    wrapper.append(label, body);

    if (!isUser && sources.length) {
        const sourceSection = createElement("div", "source-section");

        const sourceHeading = createElement(
            "div",
            "source-heading",
            `Evidence sources (${sources.length})`
        );

        sourceSection.appendChild(sourceHeading);

        sources.forEach((source) => {
            const details = document.createElement("details");
            details.className = "source-card";

            const summary = document.createElement("summary");

            const title = source.title || "Document";
            const page = source.page ?? "Unknown";

            summary.textContent =
                `[${source.index ?? "?"}] ${title} · Page ${page}`;

            const excerpt = createElement(
                "p",
                "source-excerpt",
                source.excerpt || "No excerpt available."
            );

            details.append(summary, excerpt);
            sourceSection.appendChild(details);
        });

        wrapper.appendChild(sourceSection);
    }

    if (!isUser && options.feedback !== false) {
        const feedback = createElement("div", "message-feedback");

        const helpful = createElement("button", "", "Helpful");
        const unhelpful = createElement("button", "", "Not helpful");

        helpful.type = "button";
        unhelpful.type = "button";

        helpful.addEventListener("click", () => {
            submitFeedback(1, helpful, feedback);
        });

        unhelpful.addEventListener("click", () => {
            submitFeedback(-1, unhelpful, feedback);
        });

        feedback.append(
            createElement("span", "", "Was this answer useful?"),
            helpful,
            unhelpful
        );

        wrapper.appendChild(feedback);
    }

    elements.messages.appendChild(wrapper);

    wrapper.scrollIntoView({
        behavior: "smooth",
        block: "end"
    });
}


function renderTyping() {
    if (!elements.messages) return null;

    const typing = createElement(
        "div",
        "message assistant-message typing-indicator",
        "Searching your knowledge base..."
    );

    elements.messages.appendChild(typing);

    typing.scrollIntoView({
        behavior: "smooth",
        block: "end"
    });

    return typing;
}


function clearChat() {
    if (elements.messages) {
        elements.messages.replaceChildren();
    }

    state.conversationId = null;

    if (elements.question) {
        elements.question.value = "";
        elements.question.focus();
    }
}


function setChatSending(value) {
    state.sending = value;

    const button = elements.chatForm?.querySelector(
        'button[type="submit"]'
    );

    if (button) {
        button.disabled = value;
        button.textContent = value ? "Thinking..." : "Send";
    }

    if (elements.question) {
        elements.question.disabled = value;
    }
}


/* =========================================================
   CHAT API
   ========================================================= */

async function sendQuestion(question) {
    const cleanQuestion = String(question || "").trim();

    if (cleanQuestion.length < 3) {
        notify("Please enter a question with at least 3 characters.", "error");
        return;
    }

    if (cleanQuestion.length > 2000) {
        notify("Question cannot exceed 2,000 characters.", "error");
        return;
    }

    if (state.sending) return;

    setChatSending(true);

    renderMessage("user", cleanQuestion);

    const typing = renderTyping();

    if (elements.question) {
        elements.question.value = "";
    }

    try {
        const payload = {
            question: cleanQuestion
        };

        if (state.conversationId) {
            payload.conversation_id = state.conversationId;
        }

        const result = await apiRequest("/api/chat", {
            method: "POST",
            body: JSON.stringify(payload)
        });

        typing?.remove();

        if (result.conversation_id) {
            state.conversationId = result.conversation_id;
        }

        const status = result.status || "answered";

        renderMessage(
            "assistant",
            result.answer || "The server returned an empty response.",
            result.sources || []
        );

        if (status === "pending_approval") {
            notify("Your request is waiting for administrator approval.");
        } else if (status === "no_evidence") {
            notify("No supporting evidence was found.");
        } else if (status === "guardrail_blocked") {
            notify("The response was blocked by a security guardrail.", "error");
        }

    } catch (error) {
        typing?.remove();

        renderMessage(
            "assistant",
            `Unable to complete your request: ${error.message}`,
            [],
            { feedback: false }
        );

        notify(error.message, "error");

    } finally {
        setChatSending(false);
        elements.question?.focus();
    }
}


elements.chatForm?.addEventListener("submit", async (event) => {
    event.preventDefault();
    await sendQuestion(elements.question?.value);
});


elements.newChat?.addEventListener("click", () => {
    clearChat();
    notify("New conversation started.", "success");
});


document.querySelectorAll(".suggestions button[data-q]").forEach((button) => {
    button.addEventListener("click", () => {
        sendQuestion(button.dataset.q);
    });
});


/* =========================================================
   CONVERSATION HISTORY
   ========================================================= */

async function loadConversation(conversationId) {
    if (!conversationId) return;

    try {
        const result = await apiRequest(
            `/api/conversations/${encodeURIComponent(conversationId)}/messages`
        );

        elements.messages?.replaceChildren();

        state.conversationId = conversationId;

        const messages = Array.isArray(result.messages)
            ? result.messages
            : [];

        messages.forEach((message) => {
            const role = message.role;

            if (role !== "user" && role !== "assistant") return;

            renderMessage(role, message.content || "", [], {
                feedback: role === "assistant"
            });
        });

        notify("Conversation loaded.", "success");

    } catch (error) {
        notify(`Could not load conversation: ${error.message}`, "error");
    }
}


/* =========================================================
   FEEDBACK
   ========================================================= */

async function submitFeedback(rating, button, container) {
    button.disabled = true;

    try {
        await apiRequest("/api/feedback", {
            method: "POST",
            body: JSON.stringify({
                document_id: null,
                rating,
                note: ""
            })
        });

        container.replaceChildren(
            createElement("span", "", "Thank you for your feedback.")
        );

    } catch (error) {
        button.disabled = false;
        notify(`Feedback could not be saved: ${error.message}`, "error");
    }
}


/* =========================================================
   DOCUMENT UPLOAD
   ========================================================= */

elements.file?.addEventListener("change", () => {
    const file = elements.file.files?.[0];

    if (elements.fileLabel) {
        elements.fileLabel.textContent =
            file?.name || "Choose a file or browse";
    }
});


async function uploadDocument(file) {
    if (state.uploading) return;

    if (!file) {
        notify("Choose a document first.", "error");
        return;
    }

    const extension = file.name.split(".").pop().toLowerCase();

    if (!["pdf", "docx", "txt", "md"].includes(extension)) {
        notify("Only PDF, DOCX, TXT and Markdown files are supported.", "error");
        return;
    }

    state.uploading = true;

    const submitButton = elements.uploadForm?.querySelector(
        'button[type="submit"], button:not([type])'
    );

    if (submitButton) {
        submitButton.disabled = true;
        submitButton.textContent = "Uploading...";
    }

    try {
        // Stage 1: Request a presigned S3 URL.
        const initialized = await apiRequest("/api/documents/uploads", {
            method: "POST",
            body: JSON.stringify({
                filename: file.name
            })
        });

        if (!initialized.upload_url || !initialized.document_id) {
            throw new Error("The server returned an invalid upload response.");
        }

        // Stage 2: Upload bytes directly to S3.
        await loadDocuments();
        await new Promise((resolve, reject) => {
            const xhr = new XMLHttpRequest();
            xhr.open("PUT", initialized.upload_url);
            Object.entries(initialized.headers).forEach(([k, v]) => xhr.setRequestHeader(k, v));
            xhr.upload.onprogress = (e) => {
                if (e.lengthComputable && submitButton) {
                    submitButton.textContent = `Uploading to S3 ${Math.round(100 * e.loaded / e.total)}%`;
                }
            };
            xhr.onload = () => xhr.status < 300 ? resolve() : reject(new Error(`S3 upload failed with HTTP ${xhr.status}.`));
            xhr.onerror = () => reject(new Error("S3 upload blocked. Check the bucket CORS rules."));
            xhr.send(file);
        });

        // Stage 3: Start document ingestion.
        notify("File uploaded. Starting document ingestion...");

        const completed = await apiRequest("/api/documents/complete", {
            method: "POST",
            body: JSON.stringify({
                document_id: initialized.document_id
            })
        });

        notify(
            completed.status === "ready"
                ? "Document successfully indexed!"
                : `Document status: ${completed.status}`,
            completed.status === "ready" ? "success" : "info"
        );

        elements.uploadForm?.reset();

        if (elements.fileLabel) {
            elements.fileLabel.textContent = "Choose a file or browse";
        }

        await loadDocuments();

    } catch (error) {
        notify(`Upload failed: ${error.message}`, "error");

    } finally {
        state.uploading = false;

        if (submitButton) {
            submitButton.disabled = false;
            submitButton.textContent = "Upload document";
        }
    }
}


elements.uploadForm?.addEventListener("submit", async (event) => {
    event.preventDefault();

    const file = elements.file?.files?.[0];

    await uploadDocument(file);
});


/* =========================================================
   DOCUMENT LIBRARY
   ========================================================= */

function renderDocument(documentData) {
    const card = createElement("div", "document-card");

    const icon = createElement("div", "document-icon", "▤");

    const information = createElement("div", "document-information");

    const title = createElement(
        "strong",
        "document-title",
        documentData.title || "Untitled document"
    );

    const metadata = createElement(
        "span",
        "document-metadata",
        `Version ${documentData.current_version ?? 1} · ${formatDate(documentData.created_at)}`
    );

    information.append(title, metadata);

    const status = createElement(
        "span",
        `document-status status-${statusClass(documentData.status)}`,
        documentData.status || "unknown"
    );

    if (documentData.status === "processing") {
        const bar = document.createElement("progress");
        if (documentData.progress_total) {
            bar.max = documentData.progress_total;
            bar.value = documentData.progress_done;
        }
        const count = documentData.progress_total
            ? ` ${documentData.progress_done}/${documentData.progress_total} chunks` : "";
        information.append(createElement("span", "document-metadata", `${documentData.stage}${count}`), bar);
    }
    const note = documentData.error_message
        || (documentData.chunk_count ? `${documentData.chunk_count} chunks indexed` : "");
    if (note) information.append(createElement("span", "document-metadata", note));
    card.append(icon, information, status);
    return card;
}


async function loadDocuments() {
    if (!elements.docs) return;

    if (!elements.docs.children.length) showLoading(elements.docs, "Loading your documents...");
    clearTimeout(state.poll);

    try {
        const result = await apiRequest("/api/documents");

        const documents = Array.isArray(result.documents)
            ? result.documents
            : [];

        elements.docs.replaceChildren();

        if (!documents.length) {
            showEmpty(
                elements.docs,
                "No documents found. Upload your first document to get started."
            );
            return;
        }

        documents.forEach((documentData) => {
            elements.docs.appendChild(renderDocument(documentData));
        });
        if (documents.some((d) => d.status === "processing")) {
            state.poll = setTimeout(loadDocuments, 1500);
        }

    } catch (error) {
        showEmpty(
            elements.docs,
            `Unable to load documents: ${error.message}`
        );
    }
}


/* =========================================================
   APPROVALS
   ========================================================= */

function renderApproval(approval) {
    const card = createElement("article", "approval-item");

    const information = createElement("div", "approval-information");

    const question = createElement(
        "strong",
        "approval-question",
        approval.question || "Approval request"
    );

    const metadata = createElement(
        "p",
        "approval-metadata",
        `Requester: ${approval.requester || "Unknown"} · ${formatDate(approval.created_at)}`
    );

    information.append(question, metadata);

    const status = createElement(
        "span",
        `approval-status status-${statusClass(approval.status)}`,
        approval.status || "unknown"
    );

    card.append(information, status);

    if (approval.status === "pending") {
        const actions = createElement("div", "approval-actions");

        const approve = createElement("button", "approve-button", "Approve");
        const reject = createElement("button", "reject-button", "Reject");

        approve.type = "button";
        reject.type = "button";

        approve.addEventListener("click", () => {
            decideApproval(approval.id, true, approve, reject);
        });

        reject.addEventListener("click", () => {
            decideApproval(approval.id, false, approve, reject);
        });

        actions.append(approve, reject);
        card.appendChild(actions);

    } else if (approval.reviewer) {
        card.appendChild(
            createElement(
                "p",
                "approval-metadata",
                `Reviewed by: ${approval.reviewer}`
            )
        );
    }

    return card;
}


async function loadApprovals() {
    if (!elements.approvalList) return;

    showLoading(elements.approvalList, "Loading approval requests...");

    if (elements.approvalSummary) {
        elements.approvalSummary.textContent = "";
    }

    try {
        const result = await apiRequest("/api/approvals");

        const approvals = Array.isArray(result.approvals)
            ? result.approvals
            : [];

        const pending = approvals.filter(
            (item) => item.status === "pending"
        ).length;

        if (elements.approvalSummary) {
            elements.approvalSummary.textContent =
                `${pending} pending · ${approvals.length} total requests`;
        }

        elements.approvalList.replaceChildren();

        if (!approvals.length) {
            showEmpty(
                elements.approvalList,
                "No approval requests found."
            );
            return;
        }

        approvals.forEach((approval) => {
            elements.approvalList.appendChild(
                renderApproval(approval)
            );
        });

    } catch (error) {
        showEmpty(
            elements.approvalList,
            `Unable to load approvals: ${error.message}`
        );
    }
}


async function decideApproval(id, approve, approveButton, rejectButton) {
    if (!id) return;

    const action = approve ? "approve" : "reject";

    const confirmed = window.confirm(
        `Are you sure you want to ${action} this request?`
    );

    if (!confirmed) return;

    approveButton.disabled = true;
    rejectButton.disabled = true;

    try {
        const result = await apiRequest(
            `/api/approvals/${encodeURIComponent(id)}/decision`,
            {
                method: "POST",
                body: JSON.stringify({ approve })
            }
        );

        notify(
            `Request ${result.status}. No external action was executed.`,
            "success"
        );

        await loadApprovals();

    } catch (error) {
        approveButton.disabled = false;
        rejectButton.disabled = false;

        notify(`Approval decision failed: ${error.message}`, "error");
    }
}


elements.refreshApprovals?.addEventListener("click", loadApprovals);


/* =========================================================
   ANALYTICS AND GUARDRAILS
   ========================================================= */

async function loadAnalytics() {
    if (elements.metrics) {
        elements.metrics.textContent = "Loading application metrics...";
    }

    if (elements.guardrailMetrics) {
        elements.guardrailMetrics.textContent = "Loading guardrail metrics...";
    }

    const results = await Promise.allSettled([
        apiRequest("/api/admin/metrics"),
        apiRequest("/api/admin/guardrails")
    ]);

    if (elements.metrics) {
        if (results[0].status === "fulfilled") {
            elements.metrics.textContent = JSON.stringify(
                results[0].value,
                null,
                2
            );
        } else {
            elements.metrics.textContent =
                `Unable to load metrics: ${results[0].reason.message}`;
        }
    }

    if (elements.guardrailMetrics) {
        if (results[1].status === "fulfilled") {
            elements.guardrailMetrics.textContent = JSON.stringify(
                results[1].value,
                null,
                2
            );
        } else {
            elements.guardrailMetrics.textContent =
                `Unable to load guardrails: ${results[1].reason.message}`;
        }
    }
}


/* =========================================================
   APPLICATION INITIALIZATION
   ========================================================= */

async function initializeApplication() {
    console.info("ChanduRAGSearcher frontend initialized.");

    console.info("Bound controls:", {
        chat: !!elements.chatTab,
        documents: !!elements.docsTab,
        approvals: !!elements.approvalTab,
        analytics: !!elements.adminTab,
        chatForm: !!elements.chatForm,
        uploadForm: !!elements.uploadForm
    });

    try {
        await apiRequest("/health/live");
        console.info("Backend liveness: OK");

    } catch (error) {
        console.error("Backend liveness check failed:", error);
        notify("Backend is currently unavailable.", "error");
    }

    navigate("chat");
}

document.addEventListener("DOMContentLoaded", initializeApplication);
