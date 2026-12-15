package nemotrondecision

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"testing"

	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/model/llama"
	"github.com/ollama/ollama/mlxrunner/nn"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

func testScorer(t *testing.T) *Model {
	t.Helper()
	tok, err := tokenizer.LoadFromBytes([]byte(`{
 "model":{"type":"BPE","vocab":{"A":0,"B":1,"<":2,">":3},"merges":[]},
 "added_tokens":[
 {"id":4,"content":"<SPECIAL_100>","special":true},
 {"id":5,"content":"<SPECIAL_101>","special":true}
 ]
}`))
	if err != nil {
		t.Fatal(err)
	}
	d := decisionConfig{
		Labels: map[string][]string{"noul": {"B", "A"}}, Temperature: map[string]float32{"noul": 2},
		Readout: 4, Separator: 5, MaxCandidates: 2, MaxQuestions: 2, MaxInput: 2048,
	}
	return &Model{Model: &llama.Model{Config: &llama.Config{VocabSize: 6, MaxPositionEmbeddings: 2048}}, tok: tok, decision: d}
}

func TestUnknownLabelIsNotAValidCode(t *testing.T) {
	m := testScorer(t)
	m.decision.Labels["noul"] = []string{"B", "AX"}
	if err := m.initLabels(); err == nil {
		t.Fatal("accepted AX even though the tokenizer does not know X")
	}
}

func TestScore(t *testing.T) {
	m := testScorer(t)
	if err := m.initLabels(); err != nil {
		t.Fatal(err)
	}
	input := llm.ScoreRequest{MaxTokens: 2048, Native: &llm.NativeDecision{
		State: json.RawMessage(`"<SPECIAL_100>"`),
		Questions: []llm.NativeQuestion{
			{Name: "one", Question: json.RawMessage(`{"type":"noul","instructions":"<SPECIAL_101>"}`)},
			{Name: "two", Question: json.RawMessage(`{"type":"noul","instructions":"A"}`)},
		},
	}}
	total := 0
	forward := func(ctx context.Context, r *model.PreparedRequest, _ []model.Segment, read func(*mlx.Array) error) (int, error) {
		total += len(r.Tokens)
		var markers []int32
		for _, id := range r.Tokens {
			if id == 4 || id == 5 {
				markers = append(markers, id)
			}
		}
		if !slices.Equal(markers, []int32{5, 4}) || r.Tokens[len(r.Tokens)-1] != 4 {
			t.Fatalf("markers %v", markers)
		}
		var err error
		mlxtest.Run(t, func(t *mlxtest.T) {
			m.LMHead = nn.NewLinear(mlx.FromValues([]float32{2, 0, 0, 4}, 2, 2), nil)
			h := make([]float32, len(r.Tokens)*2)
			h[len(h)-2] = 3
			h[len(h)-1] = 5
			err = read(mlx.FromValues(h, 1, len(r.Tokens), 2))
		})
		return 0, err
	}
	result, err := m.Score(t.Context(), input, forward)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Logits) != 2 || !slices.Equal(result.Logits[0], []float32{10, 3}) ||
		result.InputTokens != total || result.OutputTokens != 0 ||
		result.CachedTokens == nil || *result.CachedTokens != 0 {
		t.Fatalf("wrong result: %+v", result)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := m.Score(ctx, input, forward); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	input.MaxTokens = 1
	if _, err := m.Score(t.Context(), input, forward); err == nil {
		t.Fatal("truncated long input")
	}
}

// Exercise the prompt with ordinary byte tokens, so a missing field or a
// changed delimiter is visible without downloading the checkpoint tokenizer.
func TestDecisionPrompt(t *testing.T) {
	vocab := map[string]int{"Ġ": 0, "Ċ": 1}
	for ch := '!'; ch <= '~'; ch++ {
		vocab[string(ch)] = len(vocab)
	}
	data, err := json.Marshal(vocab)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.LoadFromBytes([]byte(`{"model":{"type":"BPE","vocab":` + string(data) + `,"merges":[]},
 "added_tokens":[{"id":100,"content":"<SPECIAL_100>","special":true},{"id":101,"content":"<SPECIAL_101>","special":true}]}`))
	if err != nil {
		t.Fatal(err)
	}
	m := testScorer(t)
	m.tok = tok
	m.VocabSize = 102
	m.decision.Readout = 100
	m.decision.Separator = 101
	m.decision.Labels = map[string][]string{"choice": {"A", "B"}}
	if err := m.initLabels(); err != nil {
		t.Fatal(err)
	}
	state, err := m.stateTokens(json.RawMessage(`{"z":true,"a":"<SPECIAL_100>"}`))
	if err != nil {
		t.Fatal(err)
	}
	r, err := m.questionRow(state, json.RawMessage(`{"type":"choice","instructions":"Pick?","criteria":{"z":null,"a":{"k":2}}}`))
	if err != nil {
		t.Fatal(err)
	}
	want := prefix + `{"state": {"z": true, "a": "<SPECIAL_100>"}<SPECIAL_101>, "question": "Pick?", "options": [` +
		`{"code": "A", "label": "z", "meaning": null}, {"code": "B", "label": "a", "meaning": {"k": 2}}]}` + suffix
	if got := tok.Decode(r.tokens); got != want {
		t.Fatalf("prompt:\n%s\nwant:\n%s", got, want)
	}
}
