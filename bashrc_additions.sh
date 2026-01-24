# Terminal Brain bash additions
PROMPT_COMMAND="history -a; history -c; history -r; $PROMPT_COMMAND"
if [[ $- == *i* ]] && [[ -z "$TMUX" ]] && [[ "$TERM_PROGRAM" != "vscode" ]]; then
    # Attach to the last detached session if any
    tmux attach-session -t $(tmux list-sessions -F '#{session_name}:#{session_attached}' | awk -F: '$2 == "0" {print $1}' | tail -1) 2>/dev/null || tmux new-session
fi
shopt -s histappend

