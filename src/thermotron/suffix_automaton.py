from collections.abc import Callable, Sequence


class PromptSuffixAutomaton:
    def __init__(self, tokens: Sequence[int]):
        self.tokens = list(tokens)
        self.next: list[dict[int, int]] = []
        self.link: list[int] = []
        self.length: list[int] = []
        self.end_positions: list[list[int]] = []
        self.last = 0
        self._new_state(0)
        for position, token_id in enumerate(self.tokens):
            self._extend(token_id, position)
        self._propagate_end_positions()

    def _new_state(self, length: int) -> int:
        self.next.append({})
        self.link.append(-1)
        self.length.append(length)
        self.end_positions.append([])
        return len(self.next) - 1

    def _extend(self, token_id: int, position: int) -> None:
        current = self._new_state(self.length[self.last] + 1)
        self.end_positions[current].append(position)
        state = self.last
        while state != -1 and token_id not in self.next[state]:
            self.next[state][token_id] = current
            state = self.link[state]
        if state == -1:
            self.link[current] = 0
        else:
            target = self.next[state][token_id]
            if self.length[state] + 1 == self.length[target]:
                self.link[current] = target
            else:
                clone = self._new_state(self.length[state] + 1)
                self.next[clone] = self.next[target].copy()
                self.link[clone] = self.link[target]
                while state != -1 and self.next[state].get(token_id) == target:
                    self.next[state][token_id] = clone
                    state = self.link[state]
                self.link[target] = self.link[current] = clone
        self.last = current

    def _propagate_end_positions(self) -> None:
        states = sorted(range(len(self.length)), key=self.length.__getitem__, reverse=True)
        for state in states:
            parent = self.link[state]
            if parent >= 0 and self.end_positions[state]:
                self.end_positions[parent].extend(self.end_positions[state])
        for positions in self.end_positions:
            positions.sort()

    def _longest_suffix_state(
        self, context: Sequence[int], max_length: int
    ) -> tuple[int, int]:
        state = 0
        matched = 0
        for token_id in context[-max_length:]:
            if token_id in self.next[state]:
                state = self.next[state][token_id]
                matched += 1
                continue
            while state != -1 and token_id not in self.next[state]:
                state = self.link[state]
            if state == -1:
                state = 0
                matched = 0
            else:
                matched = self.length[state] + 1
                state = self.next[state][token_id]
        return state, min(matched, max_length)

    def propose(
        self,
        context: Sequence[int],
        max_match_length: int,
        max_proposals: int,
        allow_match: Callable[[list[int]], bool] | None = None,
    ) -> tuple[list[int], int]:
        if max_match_length <= 0 or max_proposals <= 0 or not context:
            return [], 0

        state, matched = self._longest_suffix_state(context, max_match_length)
        while state > 0 and matched > 0:
            matched = min(matched, self.length[state])
            match = list(context[-matched:])
            if allow_match is None or allow_match(match):
                for end_position in reversed(self.end_positions[state]):
                    start = end_position + 1
                    if 0 <= start < len(self.tokens):
                        stop = min(start + max_proposals, len(self.tokens))
                        proposals = self.tokens[start:stop]
                        if proposals:
                            return proposals, matched
            state = self.link[state]
        return [], 0
