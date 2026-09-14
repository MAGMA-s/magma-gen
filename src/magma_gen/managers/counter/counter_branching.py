# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import List

from .trajectories import FinishedTrajectory, RootTrajectory
from .counter_base import BaseCounterManager

class BranchingCounterManager(BaseCounterManager):

    def extract_news_success_trajectory(self) -> List[FinishedTrajectory]:
        """
        MAin function.

        Allows to extract from each stage the success trajectory. It will get a maximum of different paths from each stage.
        If it do not allows to complete a MAX_NUMBER of trajectory
            -> It will either ask for precedent stage to release more different trajectory
            -> If each precedent do not have enought different trajectory, we will ask them to release enough trajectory from the pool (randomly sample)
            -> If it still does not enought, that means that we do not get enought success from trajectory -> will end the process.
        """
        with self.counter_lock:
            snapshot = self._build_extracted_snapshot()
            # print([f"stage {k} : {v.to_str()}" for k,v in self.per_stage_nb.items()])

        if len(snapshot) == 0:
            return []

        finished_stage : List[bool] = []
        need_data : List[int] = []
        extracted_nodes : List[List[FinishedTrajectory]] = []
        N = len(snapshot) - 1
        for i, s in enumerate(snapshot):
            e_list = [] # not extrac traj if we are the last stage
            if self.last_stage_id is None and i == N:
                # If we are the last active stage (but the last of the task is not reached), we need to launch in all case
                e_list = self._wrap_extract(s, forced=0)

            extracted_nodes.append(e_list) # COntains a list of list of nodes for each stage
            finished_stage.append(s.is_finish and len(e_list) == 0) # Set to true only if the stage is finished and wrap_extract return empty list.
            nb = 0
            if s.is_finish and not s.has_completed_stage:
                nb = self.max_launch - len(snapshot[i].optimal_suc) - len(snapshot[i].optimal_done) - len(snapshot[i].acceptable_done) - len(snapshot[i].acceptable_suc)
                # print(f"Stage {i} is finish but not completed : missing {nb} success trajectory")
                if nb < 0:
                    raise RuntimeError("Missing < 0")
            need_data.append(nb)

        # print("Finished stage : ", finished_stage)
        # print("need data : ", need_data)
        # print("traj suceed : ", [len(s.optimal_done) + len(s.acceptable_done) + len(s.acceptable_suc) + len(s.optimal_suc) for s in snapshot])
        # print("traj launched : ", [len(s.optimal_done) + len(s.acceptable_done) for s in snapshot])

        def recursive_extract_node(idx : int, send_quantity : int, original_ask : bool = True) -> tuple[int,List[FinishedTrajectory]]:

            if snapshot[idx].has_reach_max_capacity:
                return 0, [] #security to avoid like text-only stage saturating the dataset

            # We do force reset first because it allows to have more different data without having less diversity (just increasing the virtual threshold)
            new_nodes = self._wrap_extract(snapshot[idx], forced=send_quantity)
            current_nb = len(new_nodes)
            forced_rest = send_quantity - current_nb
            # print(f"force extract {current_nb} from {idx}")
            if forced_rest <= 0:
                return current_nb, new_nodes

            # We have not good different data from this stage
            if not finished_stage[idx]:
                # print(f"{idx} stop here")
                # The stage from which we are trying to extract more data is not ended
                # Therefore we will just return these one (which will make the next stage running)
                # or if 0, we are waiting for the end of one of them.
                return current_nb, new_nodes

            if idx > 0:
                # We will try to ask to previous stage for more trajectory if this stage is finish and not enought diverse traj.
                n, previous_nodes = recursive_extract_node(idx-1, forced_rest, original_ask=False)
                current_nb += n
                new_nodes.extend(previous_nodes)
                # print(f"recursive extract {n} from {idx}")
                rest = send_quantity - current_nb
                if rest <= 0 or not original_ask:
                    # Previous stage returned enough data we return
                    # Or this ask was not the main one (so we won't fullfill from this stage)
                    return current_nb, new_nodes

                if current_nb > 0 or not all(finished_stage[:idx]):
                    # print(f"{idx} have reached where there is still sub stage running or new nodes incoming")
                    # There are still some precedent stages running
                    # We launched some nodes
                    # -> We return at this level to avoid fullfilling, maybe novel nodes will brings good path
                    return current_nb, new_nodes
            else:
                # EDGE - CASE - If idx == 0 there is no previous stage so we need to fullfill.
                rest = forced_rest

            # Here that's means that ALL precedent stages are finished and do not have good path for us.
            # -> We fullfill

            # print(f"FULLFILL for stage {idx} need : {rest}. There is {len(snapshot[idx].acceptable_suc)} acceptable and {len(snapshot[idx].optimal_suc)} optimal")
            fullfiled_node = self._wrap_fullfil(snapshot[idx], rest)
            # print(f"Extended with {len(fullfiled_node)}")
            new_nodes.extend(fullfiled_node)
            return current_nb + len(fullfiled_node), new_nodes # In all case return we can't do more here

        # print([f"Stage{i} {[n.get_traj_id() for n in e]}" for i, e in enumerate(extracted_nodes)])
        # print(finished_stage)

        out : List[FinishedTrajectory] = []
        precedent_new = 0
        retry_requests : List[tuple[int, int]] = []
        for idx in range(len(snapshot)):
            rest_needed = need_data[idx] - precedent_new
            if rest_needed > 0: # If this stage requires more data than the previous one has given
                if idx == 0:
                    if snapshot[idx].success_total() > 0:
                        n = 0
                        self.logger.info(
                            (
                                "Skipping root trajectory relaunch because stage 0 already has "
                                "%d success trajectory(ies)"
                            ),
                            snapshot[idx].success_total(),
                        )
                    elif self.FORCED_ROOT_LAUNCH < 3:
                        retry_requests.append((idx, rest_needed))
                        # We are relaunching the root nodes
                        n = 1
                        out.append(RootTrajectory())
                        self.FORCED_ROOT_LAUNCH+=1
                        self.logger.info(
                            "Relaunching root trajectory attempt=%d for stage 0",
                            self.FORCED_ROOT_LAUNCH,
                        )
                    else:
                        retry_requests.append((idx, rest_needed))
                        n=0
                else:
                    retry_requests.append((idx, rest_needed))
                    # We will try to extract more data from previous stage
                    # print(f"stage {idx} needs {need_data[idx]}-{precedent_new}")
                    n, o = recursive_extract_node(idx-1, rest_needed)
                    out.extend(o)
                if n > 0:
                    finished_stage[idx] = False
            precedent_new = len(extracted_nodes[idx])

        for different_path_list in extracted_nodes:
            out.extend(different_path_list)

        with self.counter_lock:
            for i, s in enumerate(snapshot):
                self.per_stage_nb[i].optimal_suc = s.optimal_suc
                self.per_stage_nb[i].acceptable_suc = s.acceptable_suc
                self.per_stage_nb[i].optimal_done = s.optimal_done
                self.per_stage_nb[i].acceptable_done = s.acceptable_done

        self._log_retry_progress(retry_requests, len(snapshot))

        # Debug
        # d = [0]*len(snapshot)
        for traj in out:
            if not isinstance(traj, RootTrajectory):
                self.child_counter[traj.terminal_node.get_stage_id()]+=1
        #         d[traj.terminal_node.stage_id] +=1

        # print("Launching : ", d)

        # if out:
        #     print(self.child_counter)

        if len(out) > 0:
            released = [
                f"root"
                if isinstance(traj, RootTrajectory)
                else f"node={traj.terminal_node.get_id()}@s{traj.terminal_node.get_stage_id()}"
                for traj in out
            ]
            self.logger.info("Released %d trajectories for continuation: %s", len(out), released)

        return out
