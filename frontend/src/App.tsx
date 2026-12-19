
import { useCallback, useEffect, useRef, useState } from "react";
import {
  Plus, MessageSquare, PanelLeftClose, PanelLeftOpen,
  Send, Paperclip, FileText, ChevronDown, ChevronRight,
  LoaderCircle, Sparkles, Trash2, UploadCloud,
  User, RefreshCw
} from "lucide-react";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const ACTIVE_CHAT_STORAGE_KEY = "aicompany_active_chat_id";

type Source = {
  source?: string;
  filename?: string;
  file_name?: string;
  name?: string;
  page?: number;
  page_number?: number;
  content?: string;
  text?: string;
  score?: number;
};

type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  loading?: boolean;
};

type Chat = {
  id: string;
  title: string;
  messages: Message[];
  sessionId: string | null;
  messagesLoaded?: boolean;
};

type ConversationApiItem = {
  id: string;
  session_id?: string;
  title: string;
  created_at?: string;
  updated_at?: string;
  message_count?: number;
};

type MessageApiItem = {
  id: string;
  conversation_id: string;
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  status?: string;
  created_at?: string;
};

function readStoredActiveChatId(): string | null {
  try {
    return window.localStorage.getItem(ACTIVE_CHAT_STORAGE_KEY);
  } catch {
    return null;
  }
}

function writeStoredActiveChatId(chatId: string | null) {
  try {
    if (chatId) {
      window.localStorage.setItem(ACTIVE_CHAT_STORAGE_KEY, chatId);
    } else {
      window.localStorage.removeItem(ACTIVE_CHAT_STORAGE_KEY);
    }
  } catch {
    // Ignore storage errors in restricted browsing contexts.
  }
}

function deriveChatTitle(text: string): string {
  const cleaned = text.trim().replace(/\s+/g, " ");
  if (!cleaned) return "New chat";
  return cleaned.length <= 60 ? cleaned : `${cleaned.slice(0, 60).trimEnd()}...`;
}

type DocumentItem = {
  filename?: string;
  file_name?: string;
  name?: string;
  pages_indexed?: number;
  pages?: number | number[];
  chunks?: number;
};

function renderInline(text: string) {
  return text.split(/(\*\*.*?\*\*|\*.*?\*|`.*?`)/g).map((part, index) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={index}>{part.slice(2, -2)}</strong>;
    }

    if (part.startsWith("*") && part.endsWith("*")) {
      return <em key={index}>{part.slice(1, -1)}</em>;
    }

    if (part.startsWith("`") && part.endsWith("`")) {
      return <code className="answer-inline-code" key={index}>{part.slice(1, -1)}</code>;
    }

    return part;
  });
}

function AnswerContent({ content }: { content: string }) {
  const [expanded, setExpanded] = useState(false);

  const lines = content
    .split("\n")
    .map((line) =>
      line
        .replace(/\[Source:\s*[^\]]+\]/gi, "")
        .trim()
    )
    .filter(Boolean);

  const blocks = lines.map((line, index) => {
    if (/^```/.test(line)) return null;

    const heading = line.match(/^#{1,6}\s+(.+)$/);
    const boldHeading = line.match(/^\*\*(.+)\*\*[:.]?$/);
    const isBullet = /^(?:[-*+]\s*)+/.test(line);
    const isNumbered = /^\d+[.)]\s+/.test(line);

    const text = line
      .replace(/^#{1,6}\s+/, "")
      .replace(/^(?:[-*+]\s*)+/, "")
      .replace(/^\d+[.)]\s+/, "")
      .trim();

    if (!text) return null;

    if (heading || boldHeading) {
      return (
        <h3 className="answer-heading" key={index}>
          {renderInline(
            (heading?.[1] || boldHeading?.[1] || text).replace(/[:.]$/, "")
          )}
        </h3>
      );
    }

    if (isBullet || isNumbered) {
      return (
        <div className="answer-bullet" key={index}>
          <span className="answer-bullet-dot" />
          <span>{renderInline(text)}</span>
        </div>
      );
    }

    return (
      <p className="answer-paragraph" key={index}>
        {renderInline(text)}
      </p>
    );
  }).filter(Boolean);

  const limit = 6;
  const hasMore = blocks.length > limit;
  const visibleBlocks = expanded || !hasMore
    ? blocks
    : blocks.slice(0, limit);

  return (
    <div className="answer-content">
      {visibleBlocks}

      {hasMore && (
        <button
          className="answer-expand-button"
          onClick={() => setExpanded((value) => !value)}
        >
          {expanded ? "Show less" : `Show ${blocks.length - limit} more details`}
          <ChevronDown
            size={14}
            className={expanded ? "answer-expand-up" : ""}
          />
        </button>
      )}
    </div>
  );
}

function App() {
  const [chats, setChats] = useState<Chat[]>([]);
  const [activeChatId, setActiveChatId] = useState<string | null>(null);
  const [input, setInput] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [isSending, setIsSending] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [showDocuments, setShowDocuments] = useState(false);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [uploadMessage, setUploadMessage] = useState("");
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [isLoadingChats, setIsLoadingChats] = useState(true);
  const [isLoadingMessages, setIsLoadingMessages] = useState(false);
  const [chatError, setChatError] = useState("");

  const bottomRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const didInitRef = useRef(false);
  const shouldInstantScrollRef = useRef(true);

  const activeChat = chats.find((chat) => chat.id === activeChatId);
  const showChatSkeleton =
    isLoadingChats ||
    isLoadingMessages ||
    Boolean(activeChat && activeChat.messagesLoaded === false);

  useEffect(() => {
    if (showChatSkeleton || showDocuments) return;
    if (!activeChat?.messages.length) return;
    const behavior: ScrollBehavior = shouldInstantScrollRef.current
      ? "auto"
      : "smooth";
    shouldInstantScrollRef.current = false;
    bottomRef.current?.scrollIntoView({ behavior });
  }, [activeChat?.id, activeChat?.messages, showChatSkeleton, showDocuments]);

  const fetchMessagesForChat = useCallback(
    async (chatId: string): Promise<Message[] | null> => {
      const response = await fetch(
        `${API_URL}/conversations/${encodeURIComponent(chatId)}/messages`
      );
      if (!response.ok) return null;

      const data: { messages?: MessageApiItem[] } = await response.json();
      return (data.messages || []).map((msg) => ({
        id: msg.id,
        role: msg.role,
        content: msg.content,
        sources: Array.isArray(msg.sources) ? msg.sources : [],
        loading: false,
      }));
    },
    []
  );

  const loadConversationMessages = useCallback(
    async (chatId: string): Promise<Message[] | null> => {
      try {
        const loadedMessages = await fetchMessagesForChat(chatId);
        if (loadedMessages === null) return null;

        shouldInstantScrollRef.current = true;
        setChats((previous) =>
          previous.map((chat) =>
            chat.id === chatId
              ? {
                ...chat,
                messages: loadedMessages,
                messagesLoaded: true,
              }
              : chat
          )
        );
        return loadedMessages;
      } catch {
        setChatError("Failed to load conversation messages.");
        return null;
      }
    },
    [fetchMessagesForChat]
  );

  const loadConversations = useCallback(async () => {
    setIsLoadingChats(true);
    setChatError("");

    try {
      const response = await fetch(`${API_URL}/conversations`);
      if (!response.ok) {
        setChatError("Unable to load saved conversations.");
        return;
      }

      const data: { conversations?: ConversationApiItem[] } = await response.json();
      const items = data.conversations || [];

      if (items.length === 0) {
        setChats([]);
        setActiveChatId(null);
        writeStoredActiveChatId(null);
        return;
      }

      const storedId = readStoredActiveChatId();
      const nextActive =
        storedId && items.some((item) => item.id === storedId)
          ? storedId
          : items[0].id;

      // Fetch active chat messages BEFORE committing state so the welcome
      // screen never flashes and sidebar + thread hydrate in one render.
      let activeMessages: Message[] = [];
      let activeMessagesLoaded = false;
      try {
        const fetched = await fetchMessagesForChat(nextActive);
        if (fetched !== null) {
          activeMessages = fetched;
          activeMessagesLoaded = true;
        }
      } catch {
        setChatError("Failed to load conversation messages.");
      }

      const loadedChats: Chat[] = items.map((item) => ({
        id: item.id,
        title: item.title || "New chat",
        messages: item.id === nextActive ? activeMessages : [],
        sessionId: item.session_id || item.id,
        messagesLoaded: item.id === nextActive ? activeMessagesLoaded : false,
      }));

      shouldInstantScrollRef.current = true;
      setChats(loadedChats);
      setActiveChatId(nextActive);
      writeStoredActiveChatId(nextActive);
    } catch {
      setChatError("Unable to reach server to load conversations.");
    } finally {
      setIsLoadingChats(false);
    }
  }, [fetchMessagesForChat]);

  useEffect(() => {
    if (didInitRef.current) return;
    didInitRef.current = true;
    checkBackend();
    loadDocuments();
    loadConversations();
  }, [loadConversations]);

  async function checkBackend() {
    try {
      const response = await fetch(`${API_URL}/health`);
      if (!response.ok) {
        setApiOnline(false);
        return;
      }

      const data = await response.json();
      setApiOnline(
        data?.status === "healthy" && data?.agent_ready !== false
      );
    } catch {
      setApiOnline(false);
    }
  }

  async function loadDocuments() {
    try {
      const response = await fetch(`${API_URL}/documents`);
      if (!response.ok) return;

      const data = await response.json();
      setDocuments(Array.isArray(data) ? data : data.documents || []);
    } catch {
      // Documents panel remains usable when the API is unavailable.
    }
  }

  async function createConversationOnServer(title = "New chat"): Promise<Chat> {
    const response = await fetch(`${API_URL}/conversations`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title }),
    });

    if (!response.ok) {
      throw new Error(`Failed to create conversation (${response.status})`);
    }

    const created: ConversationApiItem = await response.json();
    return {
      id: created.id,
      title: created.title || title,
      messages: [],
      sessionId: created.session_id || created.id,
      messagesLoaded: true,
    };
  }

  async function createNewChat() {
    setChatError("");

    try {
      const chat = await createConversationOnServer("New chat");
      setChats((previous) => [chat, ...previous.filter((item) => item.id !== chat.id)]);
      setActiveChatId(chat.id);
      writeStoredActiveChatId(chat.id);
      setShowDocuments(false);
      setInput("");
      setTimeout(() => textareaRef.current?.focus(), 50);
    } catch {
      setChatError("Could not create a new chat. Check backend connection.");
    }
  }

  async function selectChat(chatId: string) {
    shouldInstantScrollRef.current = true;
    setActiveChatId(chatId);
    writeStoredActiveChatId(chatId);
    setShowDocuments(false);
    setChatError("");

    const existing = chats.find((chat) => chat.id === chatId);
    if (!existing?.messagesLoaded) {
      setIsLoadingMessages(true);
      try {
        await loadConversationMessages(chatId);
      } finally {
        setIsLoadingMessages(false);
      }
    }
  }

  function updateChat(chatId: string, updater: (chat: Chat) => Chat) {
    setChats((previous) =>
      previous.map((chat) => chat.id === chatId ? updater(chat) : chat)
    );
  }

  async function deleteChat(chatId: string) {
    setChatError("");

    try {
      const response = await fetch(
        `${API_URL}/conversations/${encodeURIComponent(chatId)}`,
        { method: "DELETE" }
      );

      if (!response.ok && response.status !== 404) {
        throw new Error(`Delete failed (${response.status})`);
      }

      const remaining = chats.filter((chat) => chat.id !== chatId);
      setChats(remaining);

      if (activeChatId === chatId) {
        const nextId = remaining[0]?.id || null;
        setActiveChatId(nextId);
        writeStoredActiveChatId(nextId);
        if (nextId && !remaining[0]?.messagesLoaded) {
          await loadConversationMessages(nextId);
        }
      }
    } catch {
      setChatError("Could not delete conversation. Please try again.");
    }
  }

  async function sendMessage() {
    const question = input.trim();
    if (!question || isSending) return;

    setChatError("");
    let chat = activeChat;

    if (!chat) {
      try {
        chat = await createConversationOnServer(deriveChatTitle(question));
      } catch {
        setChatError("Could not start conversation. Check backend connection.");
        return;
      }

      setChats((previous) => [chat!, ...previous.filter((item) => item.id !== chat!.id)]);
      setActiveChatId(chat.id);
      writeStoredActiveChatId(chat.id);
    }

    const chatId = chat.id;
    const sessionId = chat.sessionId || chat.id;
    const priorMessageCount = chat.messages.length;
    const clientRequestId = crypto.randomUUID();
    const derivedTitle = deriveChatTitle(question);

    const userMessage: Message = {
      id: crypto.randomUUID(),
      role: "user",
      content: question,
    };

    const assistantMessage: Message = {
      id: crypto.randomUUID(),
      role: "assistant",
      content: "",
      sources: [],
      loading: true,
    };

    setChats((previous) => {
      const updated = previous.map((current) =>
        current.id === chatId
          ? {
            ...current,
            title:
              current.title === "New chat" || current.messages.length === 0
                ? derivedTitle
                : current.title,
            messages: [...current.messages, userMessage, assistantMessage],
            messagesLoaded: true,
          }
          : current
      );
      const target = updated.find((item) => item.id === chatId);
      return target
        ? [target, ...updated.filter((item) => item.id !== chatId)]
        : updated;
    });

    setInput("");
    setIsSending(true);

    try {
      const body: {
        question: string;
        session_id: string;
        client_request_id: string;
      } = {
        question,
        session_id: sessionId,
        client_request_id: clientRequestId,
      };

      const response = await fetch(`${API_URL}/ask/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(errorText || `Request failed (${response.status})`);
      }

      if (!response.body) {
        throw new Error("Streaming response not available.");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let receivedDone = false;

      const updateAssistant = (callback: (message: Message) => Message) => {
        updateChat(chatId, (current) => ({
          ...current,
          messages: current.messages.map((message) =>
            message.id === assistantMessage.id
              ? callback(message)
              : message
          ),
        }));
      };

      function handleEvent(rawEvent: string) {
        const lines = rawEvent.split(/\r?\n/);
        let eventName = "";
        const dataLines: string[] = [];

        for (const line of lines) {
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          }

          if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trim());
          }
        }

        if (!dataLines.length) return;

        let data: {
          session_id?: string;
          content?: string;
          token?: string;
          sources?: Source[];
          message?: string;
          error?: string;
        } | Source[];

        try {
          data = JSON.parse(dataLines.join("\n"));
        } catch {
          return;
        }

        if (eventName === "metadata") {
          if (!Array.isArray(data) && data.session_id) {
            updateChat(chatId, (current) => ({
              ...current,
              sessionId: data.session_id ?? null,
            }));
          }
        } else if (eventName === "token") {
          const token = Array.isArray(data)
            ? ""
            : (data.content ?? data.token ?? "");

          updateAssistant((message) => ({
            ...message,
            content: message.content + token,
          }));
        } else if (eventName === "sources") {
          const sources = Array.isArray(data)
            ? data
            : data.sources || [];

          updateAssistant((message) => ({
            ...message,
            sources,
          }));
        } else if (eventName === "done") {
          receivedDone = true;
          if (!Array.isArray(data) && data.session_id) {
            updateChat(chatId, (current) => ({
              ...current,
              sessionId: data.session_id ?? null,
            }));
          }
        } else if (eventName === "error") {
          const errorText = Array.isArray(data)
            ? "Backend error"
            : (data.message || data.error || "Backend error");
          throw new Error(errorText);
        }
      }

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split(/\r?\n\r?\n/);
        buffer = events.pop() || "";

        for (const event of events) {
          handleEvent(event);
        }
      }

      buffer += decoder.decode();

      if (buffer.trim()) {
        handleEvent(buffer);
      }

      if (!receivedDone) {
        throw new Error("Stream ended unexpectedly before completion.");
      }

      updateAssistant((message) => ({
        ...message,
        loading: false,
      }));
    } catch (error) {
      const errorMessage = error instanceof Error
        ? error.message
        : "Something went wrong.";

      updateChat(chatId, (current) => ({
        ...current,
        messages: current.messages.map((item) =>
          item.id === assistantMessage.id
            ? {
              ...item,
              content: item.content ||
                `Sorry, something went wrong: ${errorMessage}`,
              loading: false,
            }
            : item
        ),
      }));

      // Re-sync with persisted backend state only if the server already saved
      // the completed answer; otherwise preserve the visible error message.
      try {
        const res = await fetch(
          `${API_URL}/conversations/${encodeURIComponent(chatId)}/messages`
        );
        if (res.ok) {
          const data: { messages?: MessageApiItem[] } = await res.json();
          const serverMessages = data.messages || [];
          const hasCompletedReply =
            serverMessages.length >= priorMessageCount + 2 &&
            serverMessages[serverMessages.length - 1]?.role === "assistant";
          if (hasCompletedReply) {
            setChats((previous) =>
              previous.map((c) =>
                c.id === chatId
                  ? {
                    ...c,
                    messages: serverMessages.map((msg) => ({
                      id: msg.id,
                      role: msg.role,
                      content: msg.content,
                      sources: Array.isArray(msg.sources) ? msg.sources : [],
                      loading: false,
                    })),
                    messagesLoaded: true,
                  }
                  : c
              )
            );
          }
        }
      } catch {
        // Keep the inline error visible when backend is unreachable.
      }
    } finally {
      setIsSending(false);
      checkBackend();
    }
  }

  async function uploadFile(file?: File) {
    if (!file) return;

    if (
      file.type !== "application/pdf" &&
      !file.name.toLowerCase().endsWith(".pdf")
    ) {
      setUploadMessage("Please select a PDF file.");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    setIsUploading(true);
    setUploadMessage("");

    try {
      const response = await fetch(`${API_URL}/upload`, {
        method: "POST",
        body: formData,
      });

      const rawBody = await response.text();
      let result: { detail?: string; message?: string } = {};

      if (rawBody) {
        try {
          result = JSON.parse(rawBody);
        } catch {
          result = { message: rawBody };
        }
      }

      if (!response.ok) {
        throw new Error(
          result.detail || result.message || `Upload failed (${response.status}).`
        );
      }

      setUploadMessage(
        result.message || `${file.name} uploaded successfully.`
      );

      await loadDocuments();
    } catch (error) {
      setUploadMessage(
        error instanceof Error ? error.message : "Upload failed."
      );
    } finally {
      setIsUploading(false);

      if (fileRef.current) {
        fileRef.current.value = "";
      }
    }
  }

  function handleKeyDown(event: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendMessage();
    }
  }

  function getSourceName(source: Source) {
    return (
      source.source ||
      source.filename ||
      source.file_name ||
      source.name ||
      "Document"
    );
  }

  function getSourcePage(source: Source) {
    return source.page ?? source.page_number;
  }

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "sidebar-open" : "sidebar-closed"}`}>
        <div className="sidebar-top">
          <div className="brand">
            <div className="brand-icon"><Sparkles size={19} /></div>
            {sidebarOpen && <span>AICompany</span>}
          </div>

          <button
            className="icon-button sidebar-toggle"
            onClick={() => setSidebarOpen(!sidebarOpen)}
            title="Toggle sidebar"
          >
            {sidebarOpen
              ? <PanelLeftClose size={19} />
              : <PanelLeftOpen size={19} />}
          </button>
        </div>

        <button className="new-chat-button" onClick={createNewChat}>
          <Plus size={18} />
          {sidebarOpen && <span>New chat</span>}
        </button>

        {sidebarOpen && (
          <>
            <div className="sidebar-section-label">Workspace</div>

            <button
              className={`sidebar-item ${showDocuments ? "sidebar-item-active" : ""}`}
              onClick={() => setShowDocuments(true)}
            >
              <FileText size={17} />
              <span>Documents</span>
            </button>

            <div className="sidebar-section-label history-label">Recent</div>

            <div className="chat-history">
              {chatError && (
                <p className="sidebar-empty">
                  {chatError}
                </p>
              )}

              {isLoadingChats ? (
                <div className="sidebar-skeleton" aria-hidden="true">
                  <div className="skeleton-row" />
                  <div className="skeleton-row short" />
                  <div className="skeleton-row medium" />
                </div>
              ) : chats.length === 0 ? (
                <p className="sidebar-empty">
                  Your conversations will appear here.
                </p>
              ) : null}

              {chats.map((chat) => (
                <div
                  key={chat.id}
                  className={`history-row ${activeChatId === chat.id && !showDocuments
                      ? "history-active"
                      : ""
                    }`}
                >
                  <button
                    className="history-button"
                    onClick={() => selectChat(chat.id)}
                  >
                    <MessageSquare size={16} />
                    <span>{chat.title}</span>
                  </button>

                  <button
                    className="delete-chat"
                    title="Delete chat"
                    onClick={() => deleteChat(chat.id)}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              ))}
            </div>
          </>
        )}

        <div className="sidebar-bottom">
          <div className={`connection-status ${apiOnline === false ? "offline" : ""}`}>
            <span className="status-dot" />
            {sidebarOpen && (
              <span>
                {apiOnline === null
                  ? "Connecting..."
                  : apiOnline
                    ? "API connected"
                    : "API unavailable"}
              </span>
            )}
          </div>

          {sidebarOpen && (
            <div className="sidebar-footer">
              Powered by your AICompany RAG engine
            </div>
          )}
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          {!sidebarOpen && (
            <button
              className="icon-button"
              onClick={() => setSidebarOpen(true)}
            >
              <PanelLeftOpen size={19} />
            </button>
          )}

          <div className="topbar-title">
            {showDocuments ? "Knowledge Base" : "AICompany"}
            <span className="model-pill">
              <span className="model-dot" />
              RAG Assistant
            </span>
          </div>

          <button className="topbar-new-chat" onClick={createNewChat}>
            <Plus size={17} />
            New chat
          </button>
        </header>

        {showDocuments ? (
          <section className="documents-view">
            <div className="documents-heading">
              <div className="documents-icon"><FileText size={23} /></div>
              <div>
                <h1>Knowledge Base</h1>
                <p>Manage the documents your AI assistant can search.</p>
              </div>
            </div>

            <div className="upload-card">
              <div className="upload-icon"><UploadCloud size={25} /></div>
              <h3>Upload a PDF document</h3>
              <p>Add a policy, report, or any PDF to your knowledge base.</p>

              <input
                ref={fileRef}
                type="file"
                accept=".pdf,application/pdf"
                hidden
                onChange={(event) => uploadFile(event.target.files?.[0])}
              />

              <button
                className="primary-button"
                disabled={isUploading}
                onClick={() => fileRef.current?.click()}
              >
                {isUploading
                  ? <LoaderCircle className="spin" size={17} />
                  : <Paperclip size={17} />}
                {isUploading ? "Uploading..." : "Choose PDF"}
              </button>

              {uploadMessage && (
                <p className="upload-feedback">{uploadMessage}</p>
              )}

              <span className="upload-hint">
                PDF files only · Maximum size depends on backend limit
              </span>
            </div>

            <div className="document-list-heading">
              <h2>Uploaded documents</h2>
              <button
                className="icon-button"
                onClick={loadDocuments}
                title="Refresh documents"
              >
                <RefreshCw size={17} />
              </button>
            </div>

            <div className="document-list">
              {documents.length === 0 ? (
                <div className="empty-documents">
                  No documents found. Upload a PDF to get started.
                </div>
              ) : (
                documents.map((doc, index) => {
                  const name = doc.filename ||
                    doc.file_name ||
                    doc.name ||
                    `Document ${index + 1}`;

                  const pageCount =
                    doc.pages_indexed ??
                    (Array.isArray(doc.pages) ? doc.pages.length : doc.pages);

                  return (
                    <div className="document-row" key={`${name}-${index}`}>
                      <div className="pdf-icon"><FileText size={19} /></div>
                      <div className="document-info">
                        <strong>{name}</strong>
                        <span>
                          {pageCount ? `${pageCount} pages` : "PDF document"}
                          {doc.chunks ? ` · ${doc.chunks} chunks` : ""}
                        </span>
                      </div>
                      <span className="document-type">PDF</span>
                    </div>
                  );
                })
              )}
            </div>
          </section>
        ) : (
          <section
            className={`chat-view ${showChatSkeleton || activeChat?.messages.length ? "has-messages" : "empty-chat"
              }`}
          >
            {showChatSkeleton ? (
              <div className="messages-container chat-skeleton" aria-busy="true" aria-label="Loading conversation">
                <div className="message">
                  <div className="skeleton-avatar" />
                  <div className="message-body">
                    <div className="skeleton-line name" />
                    <div className="skeleton-line medium" />
                  </div>
                </div>
                <div className="message">
                  <div className="skeleton-avatar" />
                  <div className="message-body">
                    <div className="skeleton-line name" />
                    <div className="skeleton-line full" />
                    <div className="skeleton-line full" />
                    <div className="skeleton-line short" />
                  </div>
                </div>
              </div>
            ) : !activeChat || activeChat.messages.length === 0 ? (
              <div className="welcome-screen">
                <div className="welcome-mark"><Sparkles size={27} /></div>
                <h1>How can I help you today?</h1>
                <p>
                  Ask questions about your company's documents and policies.
                </p>

                <div className="suggestion-grid">
                  {[
                    ["Annual leave policy", "How many annual leave days do employees get?"],
                    ["Remote work", "What is the company's remote work policy?"],
                    ["Leave requests", "How early should foreseeable leave be requested?"],
                  ].map(([title, question]) => (
                    <button
                      key={title}
                      className="suggestion-card"
                      onClick={() => setInput(question)}
                    >
                      <strong>{title}</strong>
                      <span>{question}</span>
                      <ChevronRight size={16} />
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="messages-container">
                {activeChat.messages.map((message) => (
                  <article
                    className={`message message-${message.role}`}
                    key={message.id}
                  >
                    <div className={`message-avatar ${message.role}`}>
                      {message.role === "user"
                        ? <User size={17} />
                        : <Sparkles size={17} />}
                    </div>

                    <div className="message-body">
                      <div className="message-author">
                        {message.role === "user" ? "You" : "AICompany"}
                      </div>

                      <div className="message-content">
                        {message.content ? (
                          <AnswerContent content={message.content} />
                        ) : message.loading ? (
                          <div className="thinking-indicator">
                            <span /><span /><span />
                          </div>
                        ) : null}

                        {message.loading && message.content && (
                          <span className="stream-cursor" />
                        )}
                      </div>

                      {!!message.sources?.length && (
                        <details className="sources-panel">
                          <summary>
                            <FileText size={15} />
                            Sources ({message.sources.length})
                            <ChevronDown
                              size={15}
                              className="source-chevron"
                            />
                          </summary>

                          <div className="sources-list">
                            {message.sources.map((source, index) => (
                              <div
                                className="source-item"
                                key={`${getSourceName(source)}-${index}`}
                              >
                                <FileText size={15} />
                                <div>
                                  <strong>{getSourceName(source)}</strong>
                                  <span>
                                    {getSourcePage(source)
                                      ? `Page ${getSourcePage(source)}`
                                      : "Retrieved source"}
                                  </span>
                                  {(source.content || source.text) && (
                                    <p>{source.content || source.text}</p>
                                  )}
                                </div>
                              </div>
                            ))}
                          </div>
                        </details>
                      )}
                    </div>
                  </article>
                ))}
                <div ref={bottomRef} />
              </div>
            )}
          </section>
        )}

        {!showDocuments && (
          <div className="composer-area">
            <div className="composer">
              <button
                className="composer-attach"
                title="Upload a PDF"
                onClick={() => setShowDocuments(true)}
              >
                <Paperclip size={19} />
              </button>

              <textarea
                ref={textareaRef}
                value={input}
                onChange={(event) => setInput(event.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Message AICompany..."
                rows={1}
                disabled={isSending}
              />

              <button
                className={`send-button ${input.trim() && !isSending ? "send-active" : ""
                  }`}
                onClick={sendMessage}
                disabled={!input.trim() || isSending}
                title="Send message"
              >
                {isSending
                  ? <LoaderCircle className="spin" size={18} />
                  : <Send size={18} />}
              </button>
            </div>

            <p className="composer-disclaimer">
              AICompany can make mistakes. Verify important information with
              the original documents.
            </p>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
