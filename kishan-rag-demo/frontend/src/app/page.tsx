"use client";
import React, { useRef, useState, useEffect } from "react";
import ReactMarkdown from "react-markdown";

type Source = {
  text: string;
  doc_name?: string;
  doc_url?: string;
  chunk_index?: number;
};

type Message = {
  sender: string;
  text: string;
  sources?: Source[];
};

export default function Home() {
  // Refs
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const audioInputRef = useRef<HTMLInputElement>(null);

  // Chat state
  const [messages, setMessages] = useState<Message[]>([
    { sender: "bot", text: "Hello! Ask me anything about your documents." },
  ]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [showSources, setShowSources] = useState<{ [key: number]: boolean }>(
    {},
  );

  // Audio state
  const [isRecording, setIsRecording] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [mediaRecorder, setMediaRecorder] = useState<MediaRecorder | null>(
    null,
  );

  // Auto-scroll to bottom when messages change
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // Audio recording handlers
  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

      // Try to use WAV format (supported by some browsers), fallback to webm
      const mimeType = MediaRecorder.isTypeSupported("audio/wav")
        ? "audio/wav"
        : MediaRecorder.isTypeSupported("audio/mp4")
          ? "audio/mp4"
          : "audio/webm";

      console.log(`Using audio format: ${mimeType}`);
      const recorder = new MediaRecorder(stream, { mimeType });
      const chunks: Blob[] = [];

      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunks.push(e.data);
      };

      recorder.onstop = async () => {
        const audioBlob = new Blob(chunks, { type: mimeType });
        const extension = mimeType.includes("wav")
          ? ".wav"
          : mimeType.includes("mp4")
            ? ".mp4"
            : ".webm";
        const audioFile = new File([audioBlob], `recording${extension}`, {
          type: mimeType,
        });

        // Transcribe but don't auto-send
        await transcribeAudio(audioFile);

        stream.getTracks().forEach((track) => track.stop());
      };

      recorder.start();
      setMediaRecorder(recorder);
      setIsRecording(true);
    } catch (err: any) {
      console.error("Microphone error:", err);
      alert(
        "Microphone access denied. Please allow microphone access and try again.",
      );
    }
  };

  const stopRecording = () => {
    if (mediaRecorder && isRecording) {
      mediaRecorder.stop();
      setIsRecording(false);
      setMediaRecorder(null);
    }
  };

  // Handle audio file upload
  const handleAudioUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      await transcribeAudio(file);
      // Reset file input
      if (audioInputRef.current) audioInputRef.current.value = "";
    }
  };

  // Transcribe audio and populate input field (don't auto-send)
  const transcribeAudio = async (file: File) => {
    try {
      setIsTranscribing(true);
      const formData = new FormData();
      formData.append("audio", file);

      const res = await fetch("http://localhost:8000/api/transcribe", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        const errorText = await res.text();
        console.error("Transcription error:", errorText);
        throw new Error(`Transcription failed`);
      }

      const data = await res.json();
      if (data.success && data.text) {
        // Set transcribed text to input field - user must click Send
        setInput(data.text);
      } else {
        throw new Error(data.error || "Transcription returned no text");
      }
    } catch (err: any) {
      console.error("Audio transcription error:", err);
      alert(
        "Could not transcribe audio. Please try again or type your message.",
      );
    } finally {
      setIsTranscribing(false);
    }
  };

  // Chat send handler
  const handleSend = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || sending || isRecording || isTranscribing) return;

    setSending(true);
    const question = input;
    setInput("");

    setMessages((msgs) => [...msgs, { sender: "user", text: question }]);

    // Prepare chat history
    const history = messages.slice(-6);

    try {
      const res = await fetch("http://localhost:8000/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, history }),
      });

      if (!res.body) throw new Error("No response from server");

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let done = false;
      let botMsg = "";
      let sources: Source[] | undefined = undefined;
      let buffer = "";

      // Add placeholder bot message
      setMessages((msgs) => [...msgs, { sender: "bot", text: "" }]);

      // Stream response character by character
      const appendCharByChar = async (text: string) => {
        for (let i = 0; i < text.length; i++) {
          botMsg += text[i];
          setMessages((msgs) => {
            const updated = [...msgs];
            const lastBotIdx = updated.findLastIndex((m) => m.sender === "bot");
            if (lastBotIdx !== -1) {
              updated[lastBotIdx] = { ...updated[lastBotIdx], text: botMsg };
            }
            return updated;
          });
          await new Promise((resolve) => setTimeout(resolve, 10));
        }
      };

      while (!done) {
        const { value, done: doneReading } = await reader.read();
        done = doneReading;
        const chunk = value ? decoder.decode(value) : "";
        buffer += chunk;

        const marker = "[[SOURCES]]";
        const markerIdx = buffer.indexOf(marker);

        if (markerIdx !== -1) {
          const answerPart = buffer.slice(0, markerIdx);
          await appendCharByChar(answerPart);

          const sourcesJson = buffer.slice(markerIdx + marker.length);
          try {
            const parsed = JSON.parse(sourcesJson);
            sources = parsed.sources;
          } catch (e) {
            sources = undefined;
          }
          buffer = "";
          done = true;
        } else {
          await appendCharByChar(buffer);
          buffer = "";
        }
      }

      // Update final message with sources
      setMessages((msgs) => {
        const updated = [...msgs];
        const lastBotIdx = updated.findLastIndex((m) => m.sender === "bot");
        if (lastBotIdx !== -1) {
          updated[lastBotIdx] = {
            ...updated[lastBotIdx],
            text: botMsg,
            sources,
          };
        }
        return updated;
      });
    } catch (err: any) {
      console.error("Chat error:", err);
      setMessages((msgs) => [
        ...msgs,
        {
          sender: "bot",
          text: "Sorry, I couldn't process your request. Please try again.",
        },
      ]);
    } finally {
      setSending(false);
    }
  };

  return (
    <main className="flex h-screen w-full bg-gradient-to-br from-gray-50 to-gray-100">
      <div className="flex flex-col w-full max-w-5xl mx-auto h-full p-4">
        {/* Header */}
        <div className="flex items-center justify-center px-6 py-4 bg-white rounded-t-2xl border-b border-gray-200 shadow-sm">
          <h1 className="text-xl font-semibold text-gray-800">
            AgriSolve Assistant
          </h1>
        </div>

        {/* Chat Messages Area */}
        <div className="flex-1 overflow-y-auto bg-white px-6 py-4 space-y-4">
          {messages.map((msg, idx) => (
            <div
              key={idx}
              className={`flex w-full ${msg.sender === "user" ? "justify-end" : "justify-start"}`}
            >
              <div
                className={`max-w-[80%] ${msg.sender === "user" ? "ml-auto" : "mr-auto"}`}
              >
                {/* Message Bubble */}
                <div
                  className={`px-4 py-3 rounded-2xl shadow-sm ${
                    msg.sender === "user"
                      ? "bg-blue-600 text-white"
                      : "bg-gray-100 text-gray-900"
                  }`}
                >
                  {msg.sender === "bot" ? (
                    <div className="prose prose-sm max-w-none prose-headings:text-gray-900 prose-p:text-gray-800 prose-a:text-blue-600 prose-strong:text-gray-900 prose-ul:text-gray-800 prose-ol:text-gray-800">
                      <ReactMarkdown>{msg.text || "..."}</ReactMarkdown>
                    </div>
                  ) : (
                    <p className="text-sm leading-relaxed whitespace-pre-wrap break-words">
                      {msg.text}
                    </p>
                  )}
                </div>

                {/* Sources Toggle */}
                {msg.sender === "bot" &&
                  msg.sources &&
                  msg.sources.length > 0 && (
                    <div className="mt-2 ml-2">
                      <button
                        type="button"
                        className="text-xs text-blue-600 hover:text-blue-700 font-medium transition-colors focus:outline-none"
                        onClick={() =>
                          setShowSources((prev) => ({
                            ...prev,
                            [idx]: !prev[idx],
                          }))
                        }
                      >
                        {showSources[idx] ? "− Hide Sources" : "+ Show Sources"}
                      </button>

                      {showSources[idx] && (
                        <div className="mt-2 p-3 bg-gray-50 rounded-xl border border-gray-200">
                          <h4 className="text-xs font-semibold text-gray-700 mb-2">
                            Retrieved Context:
                          </h4>
                          <ul className="space-y-2">
                            {msg.sources.map((source: Source, sidx: number) => (
                              <li
                                key={sidx}
                                className="text-xs text-gray-600 pl-3 border-l-2 border-gray-300"
                              >
                                <p className="italic mb-1">
                                  "{source.text.substring(0, 150)}..."
                                </p>
                                <p className="text-gray-500">
                                  <span className="font-medium">Source:</span>{" "}
                                  {source.doc_name}
                                  {source.doc_url && (
                                    <>
                                      {" • "}
                                      <a
                                        href={source.doc_url}
                                        target="_blank"
                                        rel="noopener noreferrer"
                                        className="text-blue-600 hover:text-blue-700 underline"
                                      >
                                        View Document
                                      </a>
                                    </>
                                  )}
                                </p>
                              </li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>
                  )}
              </div>
            </div>
          ))}
          <div ref={chatEndRef} />
        </div>

        {/* Input Area */}
        <div className="bg-white rounded-b-2xl border-t border-gray-200 shadow-sm">
          {/* Transcribing indicator */}
          {isTranscribing && (
            <div className="px-6 py-2 text-sm text-gray-600 bg-blue-50 border-b border-blue-100">
              <span className="inline-flex items-center gap-2">
                <svg
                  className="animate-spin h-4 w-4 text-blue-600"
                  viewBox="0 0 24 24"
                >
                  <circle
                    className="opacity-25"
                    cx="12"
                    cy="12"
                    r="10"
                    stroke="currentColor"
                    strokeWidth="4"
                    fill="none"
                  />
                  <path
                    className="opacity-75"
                    fill="currentColor"
                    d="M4 12a8 8 0 018-8v8z"
                  />
                </svg>
                Transcribing audio...
              </span>
            </div>
          )}

          <form onSubmit={handleSend} className="flex items-center gap-3 p-4">
            {/* Hidden audio file input */}
            <input
              ref={audioInputRef}
              type="file"
              accept="audio/*"
              className="hidden"
              onChange={handleAudioUpload}
            />

            {/* Microphone Button */}
            <button
              type="button"
              onClick={isRecording ? stopRecording : startRecording}
              disabled={sending || isTranscribing}
              className={`flex-shrink-0 p-3 rounded-xl transition-all duration-200 ${
                isRecording
                  ? "bg-red-500 hover:bg-red-600 shadow-md animate-pulse"
                  : "bg-gray-100 hover:bg-gray-200 text-gray-700"
              } disabled:opacity-40 disabled:cursor-not-allowed`}
              title={isRecording ? "Stop recording" : "Record voice message"}
            >
              <svg
                className="w-5 h-5"
                fill={isRecording ? "white" : "currentColor"}
                viewBox="0 0 24 24"
              >
                <path d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3z" />
                <path d="M17 11c0 2.76-2.24 5-5 5s-5-2.24-5-5H5c0 3.53 2.61 6.43 6 6.92V21h2v-3.08c3.39-.49 6-3.39 6-6.92h-2z" />
              </svg>
            </button>

            {/* Upload Audio Button */}
            <button
              type="button"
              onClick={() => audioInputRef.current?.click()}
              disabled={sending || isRecording || isTranscribing}
              className="flex-shrink-0 p-3 rounded-xl bg-gray-100 hover:bg-gray-200 text-gray-700 transition-all duration-200 disabled:opacity-40 disabled:cursor-not-allowed"
              title="Upload audio file"
            >
              <svg className="w-5 h-5" fill="currentColor" viewBox="0 0 24 24">
                <path d="M9 16h6v-6h4l-7-7-7 7h4zm-4 2h14v2H5z" />
              </svg>
            </button>

            {/* Text Input */}
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={sending || isRecording || isTranscribing}
              placeholder={
                isRecording
                  ? "Recording..."
                  : isTranscribing
                    ? "Transcribing..."
                    : "Type your message or use voice..."
              }
              className="flex-1 px-4 py-3 rounded-xl border border-gray-300 focus:border-blue-500 focus:ring-2 focus:ring-blue-200 outline-none transition-all duration-200 text-gray-900 placeholder-gray-400 disabled:bg-gray-50 disabled:cursor-not-allowed"
            />

            {/* Send Button */}
            <button
              type="submit"
              disabled={
                !input.trim() || sending || isRecording || isTranscribing
              }
              className="flex-shrink-0 px-6 py-3 bg-blue-600 hover:bg-blue-700 text-white font-medium rounded-xl transition-all duration-200 disabled:opacity-40 disabled:cursor-not-allowed shadow-sm hover:shadow-md"
            >
              {sending ? (
                <svg className="animate-spin h-5 w-5" viewBox="0 0 24 24">
                  <circle
                    className="opacity-25"
                    cx="12"
                    cy="12"
                    r="10"
                    stroke="currentColor"
                    strokeWidth="4"
                    fill="none"
                  />
                  <path
                    className="opacity-75"
                    fill="currentColor"
                    d="M4 12a8 8 0 018-8v8z"
                  />
                </svg>
              ) : (
                <svg
                  className="w-5 h-5"
                  fill="none"
                  stroke="currentColor"
                  viewBox="0 0 24 24"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth={2}
                    d="M12 19l9 2-9-18-9 18 9-2zm0 0v-8"
                  />
                </svg>
              )}
            </button>
          </form>
        </div>
      </div>
    </main>
  );
}
