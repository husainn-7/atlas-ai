import { useEffect, useRef, useState } from 'react'
import {
  BookOpen,
  FileText,
  UploadCloud,
  Database,
  Search,
  RefreshCw,
  Eye,
  Trash2,
  X,
  CheckCircle,
  AlertCircle,
  Layers,
  HardDrive,
  ShieldCheck,
  FolderOpen,
  Cpu,
  Clock,
} from 'lucide-react'

import './DocumentLibrary.css'

const API = '/api/v1'
const MAX_FILE_SIZE = 20 * 1024 * 1024

type DocumentSummary = {
  document_id: string
  filename: string
  file_format: string
  page_count: number
  total_words: number
  total_chunks: number
  imported_at: string
}

type DocumentList = {
  documents: DocumentSummary[]
  total_documents: number
}

type DocumentMetadata = {
  document_id: string
  filename: string
  file_format: string
  file_size_bytes: number
  page_count: number
  title: string | null
  author: string | null
  imported_at: string
  extraction_method: string
}

type DocumentPage = {
  page_number: number
  text: string
  character_count: number
  word_count: number
}

type DocumentChunk = {
  chunk_id: string
  document_id: string
  filename: string
  page_number: number
  chunk_index: number
  text: string
  start_character: number
  end_character: number
  character_count: number
  word_count: number
}

type DocumentDetails = {
  document_id: string
  document: {
    registry_version: number
    document: {
      metadata: DocumentMetadata
      pages: DocumentPage[]
      total_characters: number
      total_words: number
      extraction_duration_seconds: number
      warnings: string[]
    }
    chunks: DocumentChunk[]
  }
}

type PreviewTab = 'overview' | 'pages' | 'chunks'

async function request<T>(
  path: string,
  options?: RequestInit,
): Promise<T> {
  const response = await fetch(
    `${API}${path}`,
    options,
  )

  const body = await response.json().catch(() => null)

  if (!response.ok) {
    throw new Error(
      typeof body?.detail === 'string'
        ? body.detail
        : `Request failed (${response.status})`,
    )
  }

  return body as T
}

function formatBytes(bytes: number) {
  if (bytes < 1024) {
    return `${bytes} B`
  }

  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(2)} KB`
  }

  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function formatDate(value: string) {
  const date = new Date(value)

  return Number.isNaN(date.getTime())
    ? value
    : date.toLocaleString()
}

function formatLabel(value: string) {
  return value
    .replaceAll('_', ' ')
    .replace(/\b\w/g, (letter) => letter.toUpperCase())
}

function ResultValue({ value }: { value: unknown }) {
  if (value === null || value === undefined) {
    return <span>Not available</span>
  }

  if (typeof value === 'boolean') {
    return <span>{value ? 'Yes' : 'No'}</span>
  }

  if (Array.isArray(value)) {
    return (
      <div className="dl-result-values">
        {value.map((item, index) => (
          <ResultValue key={index} value={item} />
        ))}
      </div>
    )
  }

  if (typeof value === 'object') {
    return (
      <div className="dl-result-values">
        {Object.entries(value).map(([key, item]) => (
          <div key={key}>
            <strong>{formatLabel(key)}</strong>
            <ResultValue value={item} />
          </div>
        ))}
      </div>
    )
  }

  return <span>{String(value)}</span>
}

export default function DocumentLibrary() {
  const fileInput = useRef<HTMLInputElement>(null)

  const [documents, setDocuments] =
    useState<DocumentSummary[]>([])

  const [totalDocuments, setTotalDocuments] =
    useState(0)

  const [loading, setLoading] = useState(true)
  const [uploading, setUploading] = useState(false)
  const [indexing, setIndexing] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [search, setSearch] = useState('')
  const [format, setFormat] = useState('all')

  const [selectedFile, setSelectedFile] =
    useState<File | null>(null)

  const [preview, setPreview] =
    useState<DocumentDetails | null>(null)

  const [previewLoading, setPreviewLoading] =
    useState(false)

  const [previewTab, setPreviewTab] =
    useState<PreviewTab>('overview')

  const [selectedPage, setSelectedPage] =
    useState(0)

  const [selectedChunk, setSelectedChunk] =
    useState(0)

  const [error, setError] = useState('')
  const [message, setMessage] = useState('')

  const [indexResult, setIndexResult] =
    useState<Record<string, unknown> | null>(null)

  const [indexState, setIndexState] =
    useState<'unknown' | 'required' | 'built'>(
      'unknown',
    )

  const busy = uploading || indexing || deleting

  useEffect(() => {
    const controller = new AbortController()

    request<DocumentList>('/documents', {
      signal: controller.signal,
    })
      .then((data) => {
        setDocuments(data.documents)
        setTotalDocuments(data.total_documents)
      })
      .catch((err: unknown) => {
        if (!controller.signal.aborted) {
          setError(
            err instanceof Error
              ? err.message
              : 'Unable to load documents.',
          )
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false)
        }
      })

    return () => controller.abort()
  }, [])

  async function refreshDocuments() {
    setLoading(true)

    try {
      const data =
        await request<DocumentList>('/documents')

      setDocuments(data.documents)
      setTotalDocuments(data.total_documents)

    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to refresh documents.',
      )
    } finally {
      setLoading(false)
    }
  }

  function chooseFile(file: File | undefined) {
    if (!file || busy) return

    setError('')
    setMessage('')
    setSelectedFile(null)

    const extension = file.name
      .split('.')
      .pop()
      ?.toLowerCase()

    if (
      !extension ||
      !['pdf', 'txt', 'md'].includes(extension)
    ) {
      setError(
        'Unsupported format. Select a PDF, TXT or Markdown document.',
      )
      return
    }

    if (file.size === 0) {
      setError('The selected file is empty.')
      return
    }

    if (file.size > MAX_FILE_SIZE) {
      setError(
        'The document exceeds the maximum size of 20 MiB.',
      )
      return
    }

    setSelectedFile(file)
  }

  async function uploadDocument() {
    if (!selectedFile || busy) return

    const confirmed = window.confirm(
      `Import "${selectedFile.name}" into the local ATLAS document repository?\n\nThe document will be stored and processed locally.`,
    )

    if (!confirmed) return

    setUploading(true)
    setError('')
    setMessage('')

    try {
      const filename =
        encodeURIComponent(selectedFile.name)

      await request<unknown>(
        `/documents/import?filename=${filename}&confirmed=true`,
        {
          method: 'POST',
          headers: {
            'Content-Type':
              'application/octet-stream',
          },
          body: selectedFile,
        },
      )

      setMessage(
        `Successfully imported ${selectedFile.name}.`,
      )

      setSelectedFile(null)
      setIndexResult(null)
      setIndexState('required')

      if (fileInput.current) {
        fileInput.current.value = ''
      }

      await refreshDocuments()

    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Document import failed.',
      )
    } finally {
      setUploading(false)
    }
  }

  async function inspectDocument(documentId: string) {
    if (busy || previewLoading) return

    setPreviewLoading(true)
    setError('')
    setPreview(null)
    setPreviewTab('overview')
    setSelectedPage(0)
    setSelectedChunk(0)

    try {
      const data = await request<DocumentDetails>(
        `/documents/${documentId}`,
      )

      setPreview(data)

    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to retrieve document details.',
      )
    } finally {
      setPreviewLoading(false)
    }
  }

  async function deleteDocument(
    document: DocumentSummary,
  ) {
    if (busy || previewLoading) return

    const confirmed = window.confirm(
      `Remove "${document.filename}" from the ATLAS document repository?\n\nThe registered document and extracted data will be removed. The semantic index will need rebuilding.`,
    )

    if (!confirmed) return

    setDeleting(true)
    setError('')
    setMessage('')

    try {
      await request<unknown>(
        `/documents/${document.document_id}`,
        {
          method: 'DELETE',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            confirmed: true,
          }),
        },
      )

      if (
        preview?.document_id ===
        document.document_id
      ) {
        setPreview(null)
      }

      setMessage(
        `${document.filename} removed successfully.`,
      )

      setIndexState('required')
      setIndexResult(null)

      await refreshDocuments()

    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Document deletion failed.',
      )
    } finally {
      setDeleting(false)
    }
  }

  async function buildIndex() {
    if (busy || documents.length === 0) return

    const confirmed = window.confirm(
      'Build or rebuild the local FAISS semantic index?\n\nThis generates embeddings for the registered document chunks and may take some time on CPU hardware.',
    )

    if (!confirmed) return

    setIndexing(true)
    setError('')
    setMessage('')
    setIndexResult(null)
    setIndexState('unknown')

    try {
      const data =
        await request<Record<string, unknown>>(
          '/retrieval/index',
          {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
            },
            body: JSON.stringify({
              confirmed: true,
            }),
          },
        )

      setIndexResult(data)
      setIndexState('built')

      setMessage(
        'Semantic index build completed successfully.',
      )

    } catch (err) {
      setIndexState('required')

      setError(
        err instanceof Error
          ? err.message
          : 'Semantic index build failed.',
      )
    } finally {
      setIndexing(false)
    }
  }

  const totalPages = documents.reduce(
    (sum, document) => sum + document.page_count,
    0,
  )

  const totalWords = documents.reduce(
    (sum, document) => sum + document.total_words,
    0,
  )

  const totalChunks = documents.reduce(
    (sum, document) => sum + document.total_chunks,
    0,
  )

  const filteredDocuments = documents.filter(
    (document) =>
      document.filename
        .toLowerCase()
        .includes(search.toLowerCase()) &&
      (
        format === 'all' ||
        document.file_format === format
      ),
  )

  const extractedDocument =
    preview?.document.document

  const metadata = extractedDocument?.metadata

  const currentPage =
    extractedDocument?.pages[selectedPage]

  const currentChunk =
    preview?.document.chunks[selectedChunk]

  return (
    <div className="dl-workspace">

      {/* Knowledge intelligence banner */}

      <section className="dl-banner">

        <div className="dl-banner-content">

          <div className="dl-eyebrow">
            <BookOpen size={15} />
            LOCAL KNOWLEDGE INTELLIGENCE
          </div>

          <h2>Knowledge without boundaries.</h2>

          <p>
            Build your research knowledge base.
            Import documents, inspect extracted
            information and prepare your library
            for intelligent semantic retrieval.
          </p>

          <div className="dl-tags">

            <span>
              <ShieldCheck size={14} />
              Local storage
            </span>

            <span>
              <Database size={14} />
              FAISS indexing
            </span>

            <span>
              <Cpu size={14} />
              384-dimensional embeddings
            </span>

          </div>

        </div>

        <div className="dl-banner-icon">
          <BookOpen size={60} strokeWidth={1.2} />
        </div>

      </section>

      {/* Real document statistics */}

      <div className="dl-stat-grid">

        {[
          {
            label: 'Documents',
            value: totalDocuments,
            icon: FolderOpen,
          },
          {
            label: 'Total pages',
            value: totalPages,
            icon: FileText,
          },
          {
            label: 'Extracted words',
            value: totalWords,
            icon: BookOpen,
          },
          {
            label: 'Text chunks',
            value: totalChunks,
            icon: Layers,
          },
        ].map((item) => (
          <div className="dl-stat" key={item.label}>

            <div>
              <item.icon size={18} />
              {item.label}
            </div>

            <strong>
              {loading
                ? '—'
                : item.value.toLocaleString()
              }
            </strong>

            <span>Local document repository</span>

          </div>
        ))}

      </div>

      {/* Document upload */}

      <section className="dl-panel">

        <div className="dl-panel-heading">

          <div>
            <div className="dl-eyebrow">
              KNOWLEDGE ACQUISITION
            </div>

            <h3>Import research documents</h3>
          </div>

          <UploadCloud size={23} />

        </div>

        <input
          ref={fileInput}
          type="file"
          accept=".pdf,.txt,.md"
          hidden
          onChange={(event) => {
            chooseFile(event.target.files?.[0])
            event.target.value = ''
          }}
        />

        <div
          className={
            `dl-dropzone ${dragging ? 'dl-dragging' : ''}`
          }
          onDragOver={(event) => {
            event.preventDefault()

            if (!busy) {
              setDragging(true)
            }
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault()
            setDragging(false)

            if (!busy) {
              chooseFile(event.dataTransfer.files[0])
            }
          }}
        >

          <div className="dl-upload-icon">
            <UploadCloud
              size={34}
              strokeWidth={1.5}
            />
          </div>

          <h4>Drop your research document here</h4>

          <p>
            Import academic papers, research notes,
            technical documentation and text files.
          </p>

          <button
            type="button"
            className="dl-secondary-button"
            disabled={busy}
            onClick={() => fileInput.current?.click()}
          >
            Browse files
          </button>

          <span className="dl-upload-formats">
            PDF · TXT · MD · Maximum 20 MiB
          </span>

        </div>

        {selectedFile && (
          <div className="dl-selected-file">

            <div className="dl-file-icon">
              <FileText size={24} />
            </div>

            <div className="dl-selected-information">

              <strong>{selectedFile.name}</strong>

              <span>
                {formatBytes(selectedFile.size)}
                {' · Ready to import'}
              </span>

            </div>

            <button
              type="button"
              className="dl-icon-button"
              title="Remove selected file"
              aria-label="Remove selected file"
              disabled={busy}
              onClick={() => setSelectedFile(null)}
            >
              <X size={19} />
            </button>

            <button
              type="button"
              className="dl-primary-button"
              disabled={busy}
              onClick={uploadDocument}
            >
              {uploading
                ? <RefreshCw
                    size={17}
                    className="dl-spin"
                  />
                : <UploadCloud size={17} />
              }

              {uploading
                ? 'Importing...'
                : 'Import document'
              }
            </button>

          </div>
        )}

      </section>

      {/* Request feedback */}

      {error && (
        <div className="dl-error" role="alert">

          <AlertCircle size={21} />

          <div>
            <strong>Operation unsuccessful</strong>
            <p>{error}</p>
          </div>

          <button
            type="button"
            className="dl-icon-button"
            aria-label="Dismiss error"
            onClick={() => setError('')}
          >
            <X size={17} />
          </button>

        </div>
      )}

      {message && (
        <div className="dl-success" role="status">

          <CheckCircle size={21} />

          <span>{message}</span>

          <button
            type="button"
            className="dl-icon-button"
            aria-label="Dismiss message"
            onClick={() => setMessage('')}
          >
            <X size={17} />
          </button>

        </div>
      )}

      {/* Document repository */}

      <section className="dl-panel">

        <div className="dl-panel-heading">

          <div>
            <div className="dl-eyebrow">
              DOCUMENT REGISTRY
            </div>

            <h3>Knowledge repository</h3>
          </div>

          <button
            type="button"
            className="dl-secondary-button"
            disabled={loading || busy}
            onClick={refreshDocuments}
          >
            <RefreshCw
              size={16}
              className={loading ? 'dl-spin' : ''}
            />
            Refresh
          </button>

        </div>

        <div className="dl-toolbar">

          <div className="dl-search">

            <Search size={18} />

            <input
              value={search}
              placeholder="Search documents..."
              aria-label="Search documents"
              onChange={(event) =>
                setSearch(event.target.value)
              }
            />

          </div>

          <select
            value={format}
            aria-label="Filter document format"
            onChange={(event) =>
              setFormat(event.target.value)
            }
          >
            <option value="all">All formats</option>
            <option value="pdf">PDF</option>
            <option value="txt">Text files</option>
            <option value="md">Markdown</option>
          </select>

        </div>

        <div className="dl-table-wrapper">

          <table className="dl-table">

            <thead>
              <tr>
                <th>Document</th>
                <th>Format</th>
                <th>Pages</th>
                <th>Words</th>
                <th>Chunks</th>
                <th>Actions</th>
              </tr>
            </thead>

            <tbody>

              {filteredDocuments.map((document) => (
                <tr key={document.document_id}>

                  <td>

                    <div className="dl-document-name">

                      <div className="dl-file-icon">
                        <FileText size={20} />
                      </div>

                      <div>

                        <strong>
                          {document.filename}
                        </strong>

                        <span>
                          {formatDate(
                            document.imported_at,
                          )}
                        </span>

                      </div>

                    </div>

                  </td>

                  <td>
                    <span
                      className={
                        `dl-format dl-format-${document.file_format}`
                      }
                    >
                      {document.file_format.toUpperCase()}
                    </span>
                  </td>

                  <td>{document.page_count}</td>

                  <td>
                    {document.total_words.toLocaleString()}
                  </td>

                  <td>{document.total_chunks}</td>

                  <td>

                    <div className="dl-actions">

                      <button
                        type="button"
                        className="dl-icon-button"
                        title="Inspect document"
                        aria-label={`Inspect ${document.filename}`}
                        disabled={busy || previewLoading}
                        onClick={() =>
                          inspectDocument(
                            document.document_id,
                          )
                        }
                      >
                        <Eye size={18} />
                      </button>

                      <button
                        type="button"
                        className="dl-icon-button dl-delete-button"
                        title="Delete document"
                        aria-label={`Delete ${document.filename}`}
                        disabled={busy || previewLoading}
                        onClick={() =>
                          deleteDocument(document)
                        }
                      >
                        <Trash2 size={17} />
                      </button>

                    </div>

                  </td>

                </tr>
              ))}

            </tbody>

          </table>

          {loading && (
            <div className="dl-empty">

              <RefreshCw
                size={30}
                className="dl-spin"
              />

              <p>Loading document repository...</p>

            </div>
          )}

          {!loading &&
            filteredDocuments.length === 0 && (
              <div className="dl-empty">

                <FolderOpen
                  size={42}
                  strokeWidth={1.2}
                />

                <h4>No documents found</h4>

                <p>
                  {documents.length === 0
                    ? 'Import a document to build your knowledge base.'
                    : 'No documents match your current filters.'
                  }
                </p>

              </div>
            )
          }

        </div>

        <div className="dl-table-footer">

          Showing {filteredDocuments.length}
          {' of '}
          {totalDocuments} documents

        </div>

      </section>

      {/* Document inspector */}

      {previewLoading && (
        <section
          className="dl-panel dl-empty"
          role="status"
        >

          <RefreshCw
            size={30}
            className="dl-spin"
          />

          <p>Retrieving extracted document...</p>

        </section>
      )}

      {preview && metadata && extractedDocument && (
        <section className="dl-panel dl-preview">

          <div className="dl-panel-heading">

            <div>
              <div className="dl-eyebrow">
                DOCUMENT INTELLIGENCE
              </div>

              <h3>{metadata.filename}</h3>
            </div>

            <button
              type="button"
              className="dl-icon-button"
              title="Close document inspector"
              aria-label="Close document inspector"
              onClick={() => setPreview(null)}
            >
              <X size={22} />
            </button>

          </div>

          <div className="dl-preview-tabs">

            {([
              'overview',
              'pages',
              'chunks',
            ] as PreviewTab[]).map((tab) => (
              <button
                type="button"
                key={tab}
                aria-pressed={previewTab === tab}
                className={
                  previewTab === tab
                    ? 'dl-tab-active'
                    : ''
                }
                onClick={() => setPreviewTab(tab)}
              >
                {formatLabel(tab)}

                {tab === 'pages' &&
                  ` (${extractedDocument.pages.length})`
                }

                {tab === 'chunks' &&
                  ` (${preview.document.chunks.length})`
                }

              </button>
            ))}

          </div>

          {previewTab === 'overview' && (
            <div className="dl-metadata-grid">

              {[
                ['Filename', metadata.filename],
                [
                  'Format',
                  metadata.file_format.toUpperCase(),
                ],
                [
                  'File size',
                  formatBytes(metadata.file_size_bytes),
                ],
                ['Pages', metadata.page_count],
                [
                  'Words',
                  extractedDocument.total_words,
                ],
                [
                  'Characters',
                  extractedDocument.total_characters,
                ],
                [
                  'Chunks',
                  preview.document.chunks.length,
                ],
                [
                  'Extraction method',
                  metadata.extraction_method,
                ],
                [
                  'Extraction duration',
                  `${extractedDocument.extraction_duration_seconds.toFixed(4)} seconds`,
                ],
                [
                  'Title',
                  metadata.title || 'Not specified',
                ],
                [
                  'Author',
                  metadata.author || 'Not specified',
                ],
                [
                  'Imported',
                  formatDate(metadata.imported_at),
                ],
              ].map(([label, value]) => (
                <div
                  className="dl-metadata-item"
                  key={label}
                >
                  <span>{label}</span>
                  <strong>{value}</strong>
                </div>
              ))}

              <div className="dl-document-id">

                <span>DOCUMENT IDENTIFIER</span>

                <code>{metadata.document_id}</code>

              </div>

              {extractedDocument.warnings.length > 0 && (
                <div className="dl-document-id">

                  <span>EXTRACTION WARNINGS</span>

                  {extractedDocument.warnings.map(
                    (warning, index) => (
                      <p key={index}>{warning}</p>
                    ),
                  )}

                </div>
              )}

            </div>
          )}

          {previewTab === 'pages' && (
            <div className="dl-content-preview">

              <div className="dl-preview-controls">

                <span>Extracted page content</span>

                <select
                  value={selectedPage}
                  aria-label="Select document page"
                  onChange={(event) =>
                    setSelectedPage(
                      Number(event.target.value),
                    )
                  }
                >

                  {extractedDocument.pages.map(
                    (page, index) => (
                      <option
                        key={page.page_number}
                        value={index}
                      >
                        Page {page.page_number}
                      </option>
                    ),
                  )}

                </select>

              </div>

              {currentPage ? (
                <>

                  <div className="dl-content-meta">

                    <span>
                      Page {currentPage.page_number}
                    </span>

                    <span>
                      {currentPage.word_count} words
                    </span>

                    <span>
                      {currentPage.character_count}
                      {' characters'}
                    </span>

                  </div>

                  <pre className="dl-extracted-text">
                    {currentPage.text}
                  </pre>

                </>
              ) : (
                <p>No extracted pages available.</p>
              )}

            </div>
          )}

          {previewTab === 'chunks' && (
            <div className="dl-content-preview">

              <div className="dl-preview-controls">

                <span>Semantic text chunks</span>

                <select
                  value={selectedChunk}
                  aria-label="Select document chunk"
                  onChange={(event) =>
                    setSelectedChunk(
                      Number(event.target.value),
                    )
                  }
                >

                  {preview.document.chunks.map(
                    (chunk, index) => (
                      <option
                        key={chunk.chunk_id}
                        value={index}
                      >
                        Chunk {index + 1}
                      </option>
                    ),
                  )}

                </select>

              </div>

              {currentChunk ? (
                <>

                  <div className="dl-content-meta">

                    <span>
                      Page {currentChunk.page_number}
                    </span>

                    <span>
                      {currentChunk.word_count} words
                    </span>

                    <span>
                      Characters
                      {' '}
                      {currentChunk.start_character}
                      {'–'}
                      {currentChunk.end_character}
                    </span>

                  </div>

                  <pre className="dl-extracted-text">
                    {currentChunk.text}
                  </pre>

                  <div className="dl-document-id">

                    <span>CHUNK IDENTIFIER</span>

                    <code>{currentChunk.chunk_id}</code>

                  </div>

                </>
              ) : (
                <p>No semantic chunks available.</p>
              )}

            </div>
          )}

        </section>
      )}

      {/* Semantic index management */}

      <section className="dl-panel">

        <div className="dl-panel-heading">

          <div>
            <div className="dl-eyebrow">
              VECTOR INTELLIGENCE
            </div>

            <h3>Semantic index management</h3>
          </div>

          <Database size={24} />

        </div>

        <div className="dl-index-layout">

          <div className="dl-index-information">

            <div className="dl-index-symbol">

              <Database
                size={36}
                strokeWidth={1.3}
              />

            </div>

            <div>

              <h4>FAISS vector index</h4>

              <p>
                Convert extracted document chunks
                into vector embeddings for semantic
                search and grounded AI research.
              </p>

              <div className="dl-index-status">

                <span
                  className={
                    `dl-status-dot dl-status-${indexState}`
                  }
                />

                {indexing
                  ? 'Building index...'
                  : indexState === 'built'
                    ? 'Index built in this session'
                    : indexState === 'required'
                      ? 'Index rebuild required'
                      : 'Index status not checked'
                }

              </div>

            </div>

          </div>

          <div className="dl-index-specs">

            <div>
              <span>Vector engine</span>
              <strong>FAISS</strong>
            </div>

            <div>
              <span>Embedding model</span>
              <strong>all-MiniLM-L6-v2</strong>
            </div>

            <div>
              <span>Dimensions</span>
              <strong>384</strong>
            </div>

            <div>
              <span>Registered chunks</span>
              <strong>{totalChunks}</strong>
            </div>

          </div>

        </div>

        <div className="dl-index-footer">

          <div>

            <Clock size={17} />

            <span>
              Embedding generation runs locally
              and may take time on CPU hardware.
            </span>

          </div>

          <button
            type="button"
            className="dl-primary-button"
            disabled={
              busy ||
              loading ||
              totalChunks === 0
            }
            onClick={buildIndex}
          >

            {indexing
              ? <RefreshCw
                  size={17}
                  className="dl-spin"
                />
              : <Database size={17} />
            }

            {indexing
              ? 'Building semantic index...'
              : 'Build semantic index'
            }

          </button>

        </div>

        {indexResult && (
          <div className="dl-index-result">

            <h4>Index build response</h4>

            <ResultValue value={indexResult} />

          </div>
        )}

      </section>

      {/* Storage policy */}

      <section className="dl-storage-policy">

        <ShieldCheck size={25} />

        <div>

          <h4>Local-first knowledge storage</h4>

          <p>
            Imported documents and their extracted
            content are processed locally. Importing
            and indexing documents does not send
            their contents to an external language
            model service. Local document storage
            is not encrypted by ATLAS.
          </p>

        </div>

        <HardDrive size={23} />

      </section>

    </div>
  )
}