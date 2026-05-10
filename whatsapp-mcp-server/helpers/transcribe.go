package helpers

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/abadojack/whatlanggo"
)

// TranscribeOptions controls transcription behavior.
type TranscribeOptions struct {
	MessageID string
	ChatJID   string
	Language  string // optional ISO 639-1 code; empty = auto-detect from chat history
}

// TranscribeResult is what transcribeMessageHandler ultimately returns.
type TranscribeResult struct {
	Transcript       string `json:"transcript"`
	DetectedLanguage string `json:"detected_language"`
	LanguageSource   string `json:"language_source"` // "param" | "chat-history" | "auto"
}

// extractMediaToHost copies a file from inside the bridge container to the host.
// containerPath is the path the bridge returned (e.g. /project/store/<jid>/<file>.ogg).
// Returns a host-side path in /tmp; caller is responsible for cleanup.
func extractMediaToHost(containerPath string) (string, error) {
	container := ReadEnv("WA_BRIDGE_CONTAINER", "wa")

	tmp, err := os.CreateTemp("", "wa-media-*"+filepath.Ext(containerPath))
	if err != nil {
		return "", fmt.Errorf("temp file: %w", err)
	}
	hostPath := tmp.Name()
	tmp.Close()

	cmd := exec.Command("docker", "cp", fmt.Sprintf("%s:%s", container, containerPath), hostPath)
	out, err := cmd.CombinedOutput()
	if err != nil {
		os.Remove(hostPath)
		return "", fmt.Errorf("docker cp failed: %s (%w)", string(out), err)
	}
	return hostPath, nil
}

// convertToWhisperWav re-encodes audio to 16 kHz mono PCM WAV (whisper.cpp's input format).
// Returns the path to a new temp file; caller cleans up.
func convertToWhisperWav(inputPath string) (string, error) {
	tmp, err := os.CreateTemp("", "wa-whisper-*.wav")
	if err != nil {
		return "", fmt.Errorf("temp wav: %w", err)
	}
	wavPath := tmp.Name()
	tmp.Close()

	cmd := exec.Command("ffmpeg", "-y", "-i", inputPath,
		"-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", wavPath)
	out, err := cmd.CombinedOutput()
	if err != nil {
		os.Remove(wavPath)
		return "", fmt.Errorf("ffmpeg failed: %s (%w)", string(out), err)
	}
	return wavPath, nil
}

// messageLineRe matches one line of the bridge's plain-text /messages response:
//   [2026-05-10 06:13:12] Chat: NAME From: SENDER: CONTENT
// Captures (1)=sender label, (2)=content
var messageLineRe = regexp.MustCompile(`^\[[^\]]+\] Chat: [^:]+? From: ([^:]+?): (.*)$`)

// detectChatLanguage queries the bridge for recent text messages in chatJID
// and returns an ISO 639-1 code (e.g. "it") based on whatlanggo detection.
// Returns an empty string if no usable text is found.
func detectChatLanguage(chatJID string) (string, error) {
	q := fmt.Sprintf("/messages?chat=%s&limit=50&page=0&context=false", chatJID)
	data, err := callAPI(http.MethodGet, q, nil)
	if err != nil {
		return "", fmt.Errorf("fetch chat history: %w", err)
	}

	// Bridge wraps the plain-text dump as {"result":"...\n..."}; unwrap before splitting.
	var resp struct {
		Result string `json:"result"`
	}
	if err := json.Unmarshal(data, &resp); err != nil {
		return "", fmt.Errorf("parse chat history: %w", err)
	}

	var sb strings.Builder
	for _, line := range strings.Split(resp.Result, "\n") {
		m := messageLineRe.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		content := strings.TrimSpace(m[2])
		// Skip media placeholders like "[audio - Message ID: ...]"
		if strings.HasPrefix(content, "[audio") ||
			strings.HasPrefix(content, "[image") ||
			strings.HasPrefix(content, "[video") ||
			strings.HasPrefix(content, "[document") ||
			content == "" {
			continue
		}
		sb.WriteString(content)
		sb.WriteByte(' ')
	}

	sample := strings.TrimSpace(sb.String())
	if len(sample) < 20 {
		return "", nil
	}

	info := whatlanggo.Detect(sample)
	code := info.Lang.Iso6391()
	if code == "" {
		return "", nil
	}
	return code, nil
}

// runWhisper shells out to whisper-cli and returns the transcript.
// language="" tells whisper-cli to auto-detect.
func runWhisper(wavPath, language string) (string, error) {
	model := ReadEnv("WHISPER_MODEL_PATH", "")
	if model == "" {
		return "", fmt.Errorf("WHISPER_MODEL_PATH is not set; point it at a GGML whisper model file")
	}
	if _, err := os.Stat(model); err != nil {
		return "", fmt.Errorf("whisper model not found at %s: %w", model, err)
	}

	bin := ReadEnv("WHISPER_CLI_PATH", "whisper-cli")
	args := []string{"-m", model, "-nt", "-f", wavPath}
	if language != "" {
		args = append(args, "-l", language)
	} else {
		args = append(args, "-l", "auto")
	}

	cmd := exec.Command(bin, args...)
	out, err := cmd.Output()
	if err != nil {
		stderr := ""
		if exitErr, ok := err.(*exec.ExitError); ok {
			stderr = string(exitErr.Stderr)
		}
		return "", fmt.Errorf("%s failed: %s (%w)", bin, stderr, err)
	}
	return strings.TrimSpace(string(out)), nil
}

// TranscribeMessage runs the full download → extract → convert → detect → transcribe pipeline.
func TranscribeMessage(opts TranscribeOptions) (*TranscribeResult, error) {
	containerPath, err := DownloadMedia(opts.MessageID, opts.ChatJID)
	if err != nil {
		return nil, fmt.Errorf("download_media: %w", err)
	}

	oggPath, err := extractMediaToHost(containerPath)
	if err != nil {
		return nil, err
	}
	defer os.Remove(oggPath)

	wavPath, err := convertToWhisperWav(oggPath)
	if err != nil {
		return nil, err
	}
	defer os.Remove(wavPath)

	lang := opts.Language
	source := "param"
	if lang == "" {
		detected, derr := detectChatLanguage(opts.ChatJID)
		if derr == nil && detected != "" {
			lang = detected
			source = "chat-history"
		} else {
			source = "auto"
		}
	}

	transcript, err := runWhisper(wavPath, lang)
	if err != nil {
		return nil, err
	}

	return &TranscribeResult{
		Transcript:       transcript,
		DetectedLanguage: lang,
		LanguageSource:   source,
	}, nil
}
