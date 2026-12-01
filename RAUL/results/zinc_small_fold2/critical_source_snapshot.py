# Reproducibility snapshot — EvolutionaryMutationRefinementEnv


    def step(self, action):
        self.current_step += 1
        prev_util = self._utility(self.logp, self.qed, self.tanimoto, self.sa)
        action = int(action)

        moved = False
        if not self._succ:
            reward = -self.stagnation_penalty
            done = True
            return self._build_obs(), reward, done, False, self._info()

        if 0 <= action < len(self._succ):
            label, cand, _u = self._succ[action]
            self.smiles = cand
            self.visited.add(cand)
            self.actions.append(label)
            op = label.split(":", 1)[0]
            self.action_count[op] = self.action_count.get(op, 0) + 1
            self.logp, self.qed, self.tanimoto, self.sa = self._props(cand)
            moved = True
        else:
            self.equal_count += 1

        success = self._is_success(self.logp, self.qed, self.tanimoto, self.sa)
        util = self._utility(self.logp, self.qed, self.tanimoto, self.sa)

        reward = (util - prev_util) - self.step_cost
        if success:
            reward += self.success_bonus
        if not moved:
            reward -= self.step_cost

        self._succ = self._successors(self.smiles) if moved else self._succ
        done = success or (self.current_step >= self.max_steps) or (not self._succ)
        return self._build_obs(), float(reward), bool(done), False, self._info()


    def _successors(self, smiles: str) -> list[tuple[str, str, float]]:
        scored = []
        for (label, cand, logp, qed, sa) in _cached_successors(
            smiles, self.min_ring_size, self.max_ring_size
        ):
            if cand in self.visited:
                continue
            tan = tanimoto_to_lead(cand, self.lead_fp)
            if tan is None:
                continue
            u = self._utility(logp, qed, tan, sa)
            scored.append((u, cand, label))
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [(label, cand, u) for (u, cand, label) in scored[: self.max_actions]]


    def _utility(self, logp, qed, tanimoto, sa) -> float:
        return joint_utility(
            logp, qed, tanimoto, sa,
            logp_min=self.logp_min, logp_max=self.logp_max, m_logp=self.m_logp,
            qed_threshold=self.qed_threshold, tanimoto_threshold=self.tanimoto_threshold,
            sa_max=self.sa_max, m_sa=self.m_sa, utility_form="product",
        )
