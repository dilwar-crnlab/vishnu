import copy
import functools
import heapq
import logging
import math
from collections import defaultdict
from typing import Optional, Sequence, Tuple

import gym
import networkx as nx
import numpy as np
import random
from optical_rl_gym.utils import Path, Service
from optical_rl_gym.osnr_calculator import *

from .optical_network_env import OpticalNetworkEnv


class RMSAEnv(OpticalNetworkEnv):

    metadata = {
        "metrics": [
            "service_blocking_rate",
            "episode_service_blocking_rate",
            "bit_rate_blocking_rate",
            "episode_bit_rate_blocking_rate",
        ]
    }

    # Band configuration constants - defined in single place
    BAND_CONFIG = {
        'C_BAND': {
            'id': 0,
            'slots': 344,
            'start_slot': 0,
            'end_slot': 343
        },
        'L_BAND': {
            'id': 1,
            'slots': 480,  # 824 - 344
            'start_slot': 344,
            'end_slot': 823
        }
    }
    
    # Total slots for different band configurations
    SPECTRUM_RESOURCES_CONFIG = {
        1: BAND_CONFIG['C_BAND']['slots'],  # C-band only: 344 slots
        2: BAND_CONFIG['L_BAND']['end_slot'] + 1  # C+L bands: 824 slots total
    }

    def __init__(
        self,
        num_bands=None,
        topology: nx.Graph = None,
        episode_length: int = 1000,
        load: float = 10,
        mean_service_holding_time: float = 10800.0,
        mean_service_inter_arrival_time: float = 0.1,
        #num_spectrum_resources: int = 100,
        #bit_rate_selection: str = "discrete",
        bit_rates: Sequence = [10, 40, 100],
        bit_rate_probabilities: Optional[np.array] = None,
        node_request_probabilities: Optional[np.array] = None,
        #bit_rate_lower_bound: float = 25.0,
        #bit_rate_higher_bound: float = 100.0,
        seed: Optional[int] = None,
        allow_rejection: bool = False,
        reset: bool = True,
        channel_width: float = 12.5,
        k_paths=5
    ):
        super().__init__(
            topology,
            episode_length=episode_length,
            #load=mean_service_holding_time / mean_service_inter_arrival_time,
            load=load,
            mean_service_holding_time=mean_service_holding_time,
            #num_spectrum_resources=num_spectrum_resources,
            node_request_probabilities=node_request_probabilities,
            seed=seed,
            allow_rejection=allow_rejection,
            channel_width=channel_width,
            k_paths=k_paths
        )

        # make sure that modulations are set in the topology
        #assert "modulations" in self.topology.graph

    
        self.physical_params = PhysicalParameters() # for using PhysicalParameters data class
        # Initialize OSNR calculator
        self.osnr_calculator = OSNRCalculator()
        self.num_bands = num_bands
        # specific attributes for elastic optical networks

        self.episode_services_processed = 0
        self.episode_services_accepted = 0

        # Initialize network fragmentation tracking
        self.topology.graph["current_network_fragmentation"] = 0.0
        self.topology.graph["current_band_fragmentation"] = {band: 0.0 for band in range(self.num_bands)}
        self.topology.graph["previous_network_fragmentation"] = 0.0
        
        # Initialize OSNR tracking dictionaries
        self._affected_services_osnr_before = {}
        self._affected_services_osnr_after = {}

        # Initialize band time usage tracking for metrics
        self.fs_time_usage = np.zeros((self.topology.number_of_edges(), self.num_bands, self.num_spectrum_resources))
        self.last_update_time = self.current_time
        self.band_usage_time = np.zeros(self.num_bands)
        self.band_usage_counter = np.zeros(self.num_bands, dtype=np.int32)

        num_edges = self.topology.number_of_edges()
        
        # Use centralized band configuration
        self.num_spectrum_resources = self.SPECTRUM_RESOURCES_CONFIG[self.num_bands]

        #bit error rate (BER) of 10−3 are 9 dB, 12dB, 16 dB, and 18.6 dB,
        self.OSNR_th ={
            'PM_BPSK': 9,
            'PM_QPSK': 12,
            'PM_8QAM': 16,
            'PM_16QAM': 18.6
        }
        # Frequency ranges for C and L bands (in THz)
        self.band_frequencies = {
            self.BAND_CONFIG['C_BAND']['id']: {  # C-band
                'start': 191.3e12,  # Hz
                'end': 196.08e12,    # THz
            },
            self.BAND_CONFIG['L_BAND']['id']: {  # L-band
                'start': 184.4e12,  # THz
                'end': 191.3e12,    # THz
            }
        }

        self.spectrum_usage = np.zeros(
            (self.topology.number_of_edges() * self.num_bands, self.num_spectrum_resources), dtype=int
        )
        # matrix to store the spectrum allocation
        self.spectrum_slots_allocation = np.full(
            (self.topology.number_of_edges() * self.num_bands, self.num_spectrum_resources),
            fill_value=-1,
            dtype=int,
        )

        # do we allow proactive rejection or not?
        self.reject_action = 1 if allow_rejection else 0

        # defining the observation and action spaces
        self.actions_output = np.zeros((self.k_paths + 1, 
                                        self.num_bands + 1,
                                        self.num_spectrum_resources + 1), dtype=int
        )
        self.episode_actions_output = np.zeros(
            (self.k_paths + 1, self.num_bands + 1, self.num_spectrum_resources + 1), dtype=int
        )
        self.actions_taken = np.zeros((self.k_paths + 1, self.num_bands + 1, self.num_spectrum_resources + 1), dtype=int)
        
        self.episode_actions_taken = np.zeros((self.k_paths + 1, self.num_bands + 1, self.num_spectrum_resources + 1), dtype=int)
        
        self.action_space = gym.spaces.MultiDiscrete(
            (
                self.k_paths + self.reject_action,
                self.num_bands + self.reject_action,
                self.num_spectrum_resources + self.reject_action,
            )
        )
        self.observation_space = gym.spaces.Dict(
            {
                "topology": gym.spaces.Discrete(10),
                "current_service": gym.spaces.Discrete(10),
            }
        )
        self.action_space.seed(self.rand_seed)
        self.observation_space.seed(self.rand_seed)

        self.logger = logging.getLogger("rmsaenv")
        if self.logger.isEnabledFor(logging.DEBUG):
            self.logger.warning(
                "Logging is enabled for DEBUG which generates a large number of messages. "
                "Set it to INFO if DEBUG is not necessary."
            )
        self._new_service = False
        if reset:
            self.reset(only_episode_counters=False)

    def _calculate_center_frequency(self, service: Service):
        """
        Calculate center frequency for an allocation
        Args:
            Service
        Returns:
            Center frequency in THz
        """
        # Get band frequency range
        service_end_idx = service.initial_slot + service.number_slots - 1
        service_center = (service.initial_slot + service_end_idx) / 2
        
        if service.band == self.BAND_CONFIG['C_BAND']['id']:
            center_freq = self.band_frequencies[service.band]['start'] + (service_center * 12.5e9)
        elif service.band == self.BAND_CONFIG['L_BAND']['id']:
            # Adjust for L-band offset
            center_freq = self.band_frequencies[service.band]['start'] + (
                (service_center - self.BAND_CONFIG['L_BAND']['start_slot']) * 12.5e9
            )
        
        return center_freq

    # Add this method to calculate average OSNR margins
    def _calculate_avg_osnr_margin(self):
        """
        Calculate the average OSNR margin across all active connections.
        
        Returns:
            float: Average OSNR margin in dB, or 0 if no connections are active
        """
        running_services = self.topology.graph["running_services"]
        
        if not running_services:
            return 0.0
        
        # Calculate current OSNR for all running services
        total_margin = 0.0
        services_with_margin = 0
        
        for service in running_services:
            # Some older services might not have OSNR margin tracked
            if hasattr(service, 'OSNR_margin'):
                total_margin += service.OSNR_margin
                services_with_margin += 1
            else:
                # Recalculate OSNR for services that don't have it stored
                osnr_db = self.osnr_calculator.calculate_osnr(service, self.topology)
                if hasattr(service, 'modulation_format') and service.modulation_format in self.OSNR_th:
                    osnr_threshold = self.OSNR_th[service.modulation_format]
                    margin = osnr_db - osnr_threshold
                    # Store it for future reference
                    service.current_OSNR = osnr_db
                    service.OSNR_th = osnr_threshold
                    service.OSNR_margin = margin
                    
                    total_margin += margin
                    services_with_margin += 1
        
        # Return average margin or 0 if no services had margin data
        return total_margin / services_with_margin if services_with_margin > 0 else 0.0

    # Add this to track OSNR margins per band
    def _calculate_band_osnr_margins(self):
        """
        Calculate the average OSNR margin for each band.
        
        Returns:
            dict: Dictionary with average OSNR margin per band
        """
        running_services = self.topology.graph["running_services"]
        
        if not running_services:
            return {band: 0.0 for band in range(self.num_bands)}
        
        # Initialize counters and sum for each band
        band_margins = {band: 0.0 for band in range(self.num_bands)}
        band_counts = {band: 0 for band in range(self.num_bands)}
        
        for service in running_services:
            if hasattr(service, 'band') and hasattr(service, 'OSNR_margin'):
                band = service.band
                band_margins[band] += service.OSNR_margin
                band_counts[band] += 1
        
        # Calculate averages
        avg_band_margins = {
            band: band_margins[band] / band_counts[band] if band_counts[band] > 0 else 0.0
            for band in range(self.num_bands)
        }
        
        return avg_band_margins
    
    def step(self, action: [int]):
        path, band, initial_slot = action[0], action[1], action[2]
        self.actions_output[path, band, initial_slot] += 1
        
        # Initialize blocking reason tracking if not already done
        if not hasattr(self, 'blocking_reasons'):
            self.blocking_reasons = {
                'invalid_action': 0,
                'path_length_exceeded': 0,
                'no_modulation_available': 0,
                'spectrum_unavailable': 0,
                'osnr_threshold_violation': 0,
                'osnr_interference_violation': 0,
                'total_blocked': 0,
                'total_accepted': 0
            }
        
        if not hasattr(self, 'episode_blocking_reasons'):
            self.episode_blocking_reasons = {
                'invalid_action': 0,
                'path_length_exceeded': 0,
                'no_modulation_available': 0,
                'spectrum_unavailable': 0,
                'osnr_threshold_violation': 0,
                'osnr_interference_violation': 0,
                'total_blocked': 0,
                'total_accepted': 0
            }
        
        # Initialize bit rate tracking if not already done
        if not hasattr(self, 'bit_rate_requested'):
            self.bit_rate_requested = 0
            self.bit_rate_accepted = 0
            self.episode_bit_rate_requested = 0
            self.episode_bit_rate_accepted = 0
        
        # Track bit rate for current service
        current_bit_rate = self.current_service.bit_rate
        self.bit_rate_requested += current_bit_rate
        self.episode_bit_rate_requested += current_bit_rate
        
        # Start with service rejected
        self.current_service.accepted = False
        blocking_reason = None
        
        # Check if action is valid (route/band/spectrum availability check)
        if not (path < self.k_paths and band < self.num_bands and initial_slot < self.num_spectrum_resources):
            blocking_reason = 'invalid_action'
        else:
            temp_path = self.k_shortest_paths[self.current_service.source, self.current_service.destination][path]
            
            # Check path length constraint
            if temp_path.length > 4000:
                blocking_reason = 'path_length_exceeded'
            else:
                # Calculate slots needed (modulation check)
                slots = self.get_number_slots(temp_path, self.num_bands, band, self.modulations)
                
                if slots <= 0:
                    blocking_reason = 'no_modulation_available'
                else:
                    # Check if path is free (spectrum availability)
                    if not self.is_path_free(temp_path, initial_slot, slots, band):
                        blocking_reason = 'spectrum_unavailable'
                    else:
                        # Create temporary service for OSNR checks
                        temp_service = copy.deepcopy(self.current_service)
                        temp_service.bandwidth = slots * 12.5e9  # in Hz
                        temp_service.band = band
                        temp_service.initial_slot = initial_slot
                        temp_service.number_slots = slots
                        temp_service.path = temp_path
                        temp_service.center_frequency = self._calculate_center_frequency(temp_service)
                        
                        # Get modulation format
                        modulation = self.get_modulation_format(temp_path, self.num_bands, band, self.modulations)['modulation']
                        temp_service.modulation_format = modulation
                        
                        # First check OSNR for the new service (SNR condition check)
                        osnr_db = self.osnr_calculator.calculate_osnr(temp_service, self.topology)
                        
                        if osnr_db < self.OSNR_th[temp_service.modulation_format]:
                            blocking_reason = 'osnr_threshold_violation'
                        else:
                            # Check if adding this service would affect existing services' OSNR
                            # This method also stores OSNR before/after values for reward calculation
                            if not self._check_existing_services_osnr(temp_path, band, temp_service):
                                blocking_reason = 'osnr_interference_violation'
                            else:
                                # Service can be accepted - all conditions satisfied
                                self.current_service.current_OSNR = osnr_db
                                self.current_service.OSNR_th = self.OSNR_th[temp_service.modulation_format]
                                self.current_service.OSNR_margin = self.current_service.current_OSNR - self.current_service.OSNR_th
                                
                                # Provision the path (this will update network fragmentation)
                                self._provision_path(temp_path, initial_slot, slots, band, self.current_service.arrival_time)
                                self.current_service.accepted = True
                                self.current_service.modulation_format = modulation
                                self.actions_taken[path, band, initial_slot] += 1
                                self._add_release(self.current_service)
                                
                                # Update acceptance counters
                                self.blocking_reasons['total_accepted'] += 1
                                self.episode_blocking_reasons['total_accepted'] += 1
                                
                                # Update bit rate acceptance counters
                                self.bit_rate_accepted += current_bit_rate
                                self.episode_bit_rate_accepted += current_bit_rate
        
        # Record blocking reason if service was not accepted
        if not self.current_service.accepted:
            self.actions_taken[self.k_paths, self.num_bands, self.num_spectrum_resources] += 1
            
            # Clear OSNR tracking if service was blocked
            if hasattr(self, '_affected_services_osnr_before'):
                self._affected_services_osnr_before.clear()
            if hasattr(self, '_affected_services_osnr_after'):
                self._affected_services_osnr_after.clear()
            
            # Update blocking reason counters
            if blocking_reason:
                self.blocking_reasons[blocking_reason] += 1
                self.episode_blocking_reasons[blocking_reason] += 1
                self.blocking_reasons['total_blocked'] += 1
                self.episode_blocking_reasons['total_blocked'] += 1
                
                # Store blocking reason in current service for analysis
                self.current_service.blocking_reason = blocking_reason
                
                # Log detailed blocking information
                self.logger.debug(f"Service {self.current_service.service_id} blocked due to: {blocking_reason}")
        
        # Add service to history
        self.topology.graph["services"].append(self.current_service)
        
        # Get path for reward calculation
        k_paths = self.k_shortest_paths[self.current_service.source, self.current_service.destination]
        path_selected = k_paths[path] if path < self.k_paths else None
        reward = self.reward(band, path_selected)
        
        # Clean up OSNR tracking after reward calculation
        if hasattr(self, '_affected_services_osnr_before'):
            self._affected_services_osnr_before.clear()
        if hasattr(self, '_affected_services_osnr_after'):
            self._affected_services_osnr_after.clear()

        # Calculate blocking rates by reason
        total_processed = self.services_processed
        episode_total_processed = self.episode_services_processed
        
        blocking_rate_breakdown = {}
        episode_blocking_rate_breakdown = {}
        
        if total_processed > 0:
            for reason in self.blocking_reasons:
                if reason not in ['total_blocked', 'total_accepted']:
                    blocking_rate_breakdown[f"{reason}_rate"] = self.blocking_reasons[reason] / total_processed
        
        if episode_total_processed > 0:
            for reason in self.episode_blocking_reasons:
                if reason not in ['total_blocked', 'total_accepted']:
                    episode_blocking_rate_breakdown[f"episode_{reason}_rate"] = self.episode_blocking_reasons[reason] / episode_total_processed

        # Calculate bit rate blocking rates
        bit_rate_blocking_rate = (self.bit_rate_requested - self.bit_rate_accepted) / self.bit_rate_requested if self.bit_rate_requested > 0 else 0.0
        episode_bit_rate_blocking_rate = (self.episode_bit_rate_requested - self.episode_bit_rate_accepted) / self.episode_bit_rate_requested if self.episode_bit_rate_requested > 0 else 0.0

        # Create info dictionary with metrics including blocking reasons and fragmentation
        info = {
            "band": band if self.services_accepted else -1,
            "service_blocking_rate": (self.services_processed - self.services_accepted) / self.services_processed,
            "episode_service_blocking_rate": (self.episode_services_processed - self.episode_services_accepted) / self.episode_services_processed,
            "bit_rate_blocking_rate": bit_rate_blocking_rate,
            "episode_bit_rate_blocking_rate": episode_bit_rate_blocking_rate,
            "blocking_reason": blocking_reason if blocking_reason else "accepted",
            "blocking_reasons_count": self.blocking_reasons.copy(),
            "episode_blocking_reasons_count": self.episode_blocking_reasons.copy(),
            "network_fragmentation": self.topology.graph.get("current_network_fragmentation", 0.0),
            "band_fragmentation": self.topology.graph.get("current_band_fragmentation", {}).copy(),
            **blocking_rate_breakdown,
            **episode_blocking_rate_breakdown
        }

        self._new_service = False
        self._next_service()
        return (self.observation(), reward, self.episode_services_processed == self.episode_length, info,)

 
    def reward(self, band, path_selected):
        """
        Multi-component reward function considering acceptance, fragmentation, and OSNR.
        
        R_total = α·R_acceptance + β·R_fragmentation + γ·R_osnr
        
        Uses pre-computed values from network state and OSNR checks.
        
        Args:
            band: Selected band ID
            path_selected: Selected path object
            
        Returns:
            float: Calculated reward value
        """
        # Weighting coefficients (tunable hyperparameters)
        alpha = 1.0   # Acceptance weight
        beta = 0.5    # Fragmentation weight
        gamma = 10.0   # OSNR weight
        
        # ==========================================
        # Component 1: Acceptance Reward
        # ==========================================
        if self.current_service.accepted:
            R_acceptance = 10.0
        else:
            R_acceptance = -10.0
            # No fragmentation or OSNR penalties for rejected services
            return alpha * R_acceptance
        
        # ==========================================
        # Component 2: Network Fragmentation Penalty
        # ==========================================
        R_fragmentation = 0.0
        
        # Get fragmentation change from stored values (updated in _provision_path)
        current_frag = self.topology.graph.get("current_network_fragmentation", 0.0)
        previous_frag = self.topology.graph.get("previous_network_fragmentation", 0.0)
        
        # Calculate change (positive = fragmentation increased = bad)
        delta_fragmentation = current_frag - previous_frag
        
        # Normalize delta (typical range 0-50, normalize to roughly 0-5 for reward scale)
        delta_fragmentation_normalized = delta_fragmentation / 10.0
        
        # Penalty for increasing fragmentation, small reward for decreasing
        #R_fragmentation = -delta_fragmentation_normalized
        R_fragmentation = -delta_fragmentation
        
        # ==========================================
        # Component 3: OSNR Degradation Penalty
        # ==========================================
        R_osnr = 0.0
        
        # Use pre-computed OSNR values from _check_existing_services_osnr()
        if (hasattr(self, '_affected_services_osnr_before') and 
            hasattr(self, '_affected_services_osnr_after')):
            
            total_osnr_degradation = 0.0
            num_affected_services = 0
            
            # Calculate degradation using pre-computed values
            for service_id in self._affected_services_osnr_before.keys():
                if service_id in self._affected_services_osnr_after:
                    osnr_before = self._affected_services_osnr_before[service_id]
                    osnr_after = self._affected_services_osnr_after[service_id]
                    
                    # Calculate degradation (only count decreases)
                    osnr_degradation = max(0, osnr_before - osnr_after)
                    
                    # Find service to get margin info
                    service_found = None
                    for service in self.topology.graph["running_services"]:
                        if service.service_id == service_id:
                            service_found = service
                            break
                    
                    # Weight by proximity to threshold (exponential penalty near threshold)
                    if service_found and hasattr(service_found, 'OSNR_margin'):
                        margin = service_found.OSNR_margin
                        # Exponential penalty when margin < 3 dB
                        if margin < 3.0:
                            osnr_degradation *= np.exp((3.0 - margin) / 2.0)
                    
                    total_osnr_degradation += osnr_degradation
                    num_affected_services += 1
            
            # Average degradation per service (in dB)
            if num_affected_services > 0:
                avg_osnr_degradation = total_osnr_degradation / num_affected_services
                # Normalize (typical degradation 0-2 dB, normalize to 0-2 for reward scale)
                R_osnr = -avg_osnr_degradation
        
        # ==========================================
        # Total Reward
        # ==========================================
        R_total = (alpha * R_acceptance + 
                beta * R_fragmentation + 
                gamma * R_osnr)
        
        # Optional: Log components for analysis
        if hasattr(self, 'logger') and self.logger.isEnabledFor(logging.DEBUG):
            num_affected = len(self._affected_services_osnr_before) if hasattr(self, '_affected_services_osnr_before') else 0
            self.logger.debug(
                f"Service {self.current_service.service_id}: "
                f"R_total={R_total:.3f} "
                f"(R_acc={R_acceptance:.3f}, "
                f"R_frag={R_fragmentation:.3f} [Δ={delta_fragmentation:.2f}], "
                f"R_osnr={R_osnr:.3f} [affected={num_affected}])"
            )
        
        return R_total

    def reset(self, only_episode_counters=True):
        self.episode_services_processed = 0
        self.episode_services_accepted = 0
        
        # Reset episode bit rate tracking
        self.episode_bit_rate_requested = 0
        self.episode_bit_rate_accepted = 0
        
        self.episode_actions_output = np.zeros(
            (
                self.k_paths + self.reject_action,
                self.num_bands + self.reject_action,
                self.num_spectrum_resources + self.reject_action,
            ),
            dtype=int,
        )
        self.episode_actions_taken = np.zeros(
            (
                self.k_paths + self.reject_action,
                self.num_bands + self.reject_action,
                self.num_spectrum_resources + self.reject_action,
            ),
            dtype=int,
        )
        
        # Reset episode blocking reasons
        if hasattr(self, 'episode_blocking_reasons'):
            self.episode_blocking_reasons = {
                'invalid_action': 0,
                'path_length_exceeded': 0,
                'no_modulation_available': 0,
                'spectrum_unavailable': 0,
                'osnr_threshold_violation': 0,
                'osnr_interference_violation': 0,
                'total_blocked': 0,
                'total_accepted': 0
            }

        if only_episode_counters:
            if self._new_service:
                self.episode_services_processed += 1
            
            return self.observation()
        
        super().reset()

        # Reset cumulative bit rate tracking for full reset
        self.bit_rate_requested = 0
        self.bit_rate_accepted = 0
        
        # Reset cumulative blocking reasons for full reset
        self.blocking_reasons = {
            'invalid_action': 0,
            'path_length_exceeded': 0,
            'no_modulation_available': 0,
            'spectrum_unavailable': 0,
            'osnr_threshold_violation': 0,
            'osnr_interference_violation': 0,
            'total_blocked': 0,
            'total_accepted': 0
        }
        
        # Reset fragmentation tracking
        self.topology.graph["current_network_fragmentation"] = 0.0
        self.topology.graph["current_band_fragmentation"] = {band: 0.0 for band in range(self.num_bands)}
        self.topology.graph["previous_network_fragmentation"] = 0.0
        
        # Reset OSNR tracking
        self._affected_services_osnr_before = {}
        self._affected_services_osnr_after = {}

        num_edges = self.topology.number_of_edges()
        self.topology.graph["available_slots"] = np.ones((self.topology.number_of_edges() * self.num_bands, self.num_spectrum_resources), dtype=int)
        self.spectrum_slots_allocation = np.full((self.topology.number_of_edges() * self.num_bands, self.num_spectrum_resources),fill_value=-1, dtype=int,)

        self._new_service = False
        self._next_service()
        return self.observation()    


  
    def render(self, mode="human"):
        return
    
    def _check_existing_services_osnr(self, path: Path, band: int, new_service: Service) -> bool:
        """
        Check if adding the new service would affect the OSNR of existing services on the same path.
        Also stores OSNR before/after values for reward calculation.
        
        Args:
            path: The path for the new service
            band: The band for the new service
            new_service: The new service to be added
            
        Returns:
            bool: True if all existing services maintain acceptable OSNR, False otherwise
        """
        # Get all services that share at least one link with the new service path
        affected_services = []
        
        # Extract the links from the new service path
        new_path_links = [(path.node_list[i], path.node_list[i+1]) 
                        for i in range(len(path.node_list)-1)]
        
        # Get all running services from the topology
        running_services = self.topology.graph["running_services"]
        
        # Initialize storage for OSNR tracking
        self._affected_services_osnr_before = {}
        self._affected_services_osnr_after = {}
        
        # For each running service, check if it shares links with the new service
        for service in running_services:
            service_path_links = [(service.path.node_list[i], service.path.node_list[i+1]) 
                                for i in range(len(service.path.node_list)-1)]
            
            # Check for common links (intersection)
            common_links = set(new_path_links).intersection(set(service_path_links))
            
            if common_links:
                # Store OSNR before adding new service
                if hasattr(service, 'current_OSNR'):
                    self._affected_services_osnr_before[service.service_id] = service.current_OSNR
                
                affected_services.append(service)
        
        # If no services are affected, return True
        if not affected_services:
            return True
        
        # Temporarily add the new service to the topology to simulate its effect
        original_services = self.topology.graph["running_services"].copy()
        self.topology.graph["running_services"].append(new_service)
        
        # Check OSNR for all affected services
        all_osnr_ok = True
        
        for service in affected_services:
            # Calculate the new OSNR with the added service
            osnr_db = self.osnr_calculator.calculate_osnr(service, self.topology)
            
            # Store OSNR after adding new service
            self._affected_services_osnr_after[service.service_id] = osnr_db
            
            # Check if OSNR is still above threshold
            if osnr_db < self.OSNR_th[service.modulation_format]:
                all_osnr_ok = False
                break

        # If all services maintain acceptable OSNR, update their OSNR values
        if all_osnr_ok:
            for service in affected_services:
                osnr_db = self._affected_services_osnr_after[service.service_id]
                service.current_OSNR = osnr_db
                service.OSNR_margin = osnr_db - self.OSNR_th[service.modulation_format]
                self.logger.debug(f"Updated Service {service.service_id} OSNR: {osnr_db} dB, " 
                                f"Margin: {service.OSNR_margin} dB")
        else:
            # Clear the after values if check failed (service will be rejected)
            self._affected_services_osnr_after.clear()
        
        # Restore the original services list
        self.topology.graph["running_services"] = original_services
        
        return all_osnr_ok

    def _next_service(self):
        if self._new_service:
            return
    
        at = self.current_time + self.rng.expovariate(1 / self.mean_service_inter_arrival_time)
        self.current_time = at

        ht = self.rng.expovariate(1 / self.mean_service_holding_time)
        src, src_id, dst, dst_id = self._get_node_pair()

        # generate the bit rate according to the selection adopted
        BitRate = [25, 50, 75, 100]
        bit_rate = random.choice(BitRate)

        self.current_service = Service(
            self.episode_services_processed,
            src,
            src_id,
            destination=dst,
            destination_id=dst_id,
            arrival_time=at,
            holding_time=ht,
            bit_rate=bit_rate,
        )
        self._new_service = True

        self.services_processed += 1
        self.episode_services_processed += 1

        # release connections up to this point
        while len(self._events) > 0:
            (time, service_to_release) = heapq.heappop(self._events)
            if time <= self.current_time:
                self._release_path(service_to_release)
            else:  # release is not to be processed yet
                self._add_release(service_to_release)  # puts service back in the queue
                break  # breaks the loop

    def _get_path_slot_id(self, action: int) -> Tuple[int, int]:
        """
        Decodes the single action index into the path index and the slot index to be used.

        :param action: the single action index
        :return: path index and initial slot index encoded in the action
        """
        path = int(action / self.num_spectrum_resources)
        initial_slot = action % self.num_spectrum_resources
        return path, initial_slot

    def get_shift(self, band):
        """Get slot range for a specific band using centralized configuration"""
        if band == self.BAND_CONFIG['C_BAND']['id']:
            return (self.BAND_CONFIG['C_BAND']['start_slot'], 
                    self.BAND_CONFIG['C_BAND']['end_slot'] + 1)
        elif band == self.BAND_CONFIG['L_BAND']['id']:
            return (self.BAND_CONFIG['L_BAND']['start_slot'], 
                    self.BAND_CONFIG['L_BAND']['end_slot'] + 1)
        else:
            raise ValueError(f"Invalid band ID: {band}")
    
    def is_path_free(self, path: Path, initial_slot: int, number_slots: int, band) -> bool:
        x = self.get_shift(band)[0]
        initial_slot_shift = initial_slot + x
        if initial_slot_shift + number_slots > self.num_spectrum_resources:
            # logging.debug('error index' + env.parameters.rsa_algorithm)
            return False
        for i in range(len(path.node_list) - 1):
            if np.any(self.topology.graph["available_slots"][
                    ((self.topology[path.node_list[i]][path.node_list[i + 1]]["index"]) +
                    (self.topology.number_of_edges() * band)),
                    initial_slot_shift : initial_slot_shift + number_slots] == 0):
                return False
        return True

    def get_available_slots(self, path: Path, band):
        """Modified to handle directed links"""
        x = self.get_shift(band)[0]
        y = self.get_shift(band)[1]
        
        # For directed path, only consider links in the path direction
        available_slots = functools.reduce(
            np.multiply,
            self.topology.graph["available_slots"][[((self.topology[path.node_list[i]][path.node_list[i + 1]]['index']) +
                (self.topology.number_of_edges() * band))
                for i in range(len(path.node_list) - 1)], x:y])
        
        return available_slots

    def rle(inarray):
        """run length encoding. Partial credit to R rle function.
        Multi datatype arrays catered for including non Numpy
        returns: tuple (runlengths, startpositions, values)"""
        # from: https://stackoverflow.com/questions/1066758/find-length-of-sequences-of-identical-values-in-a-numpy-array-run-length-encodi
        ia = np.asarray(inarray)  # force numpy
        n = len(ia)
        if n == 0:
            return (None, None, None)
        else:
            y = np.array(ia[1:] != ia[:-1])  # pairwise unequal (string safe)
            i = np.append(np.where(y), n - 1)  # must include last element posi
            z = np.diff(np.append(-1, i))  # run lengths
            p = np.cumsum(np.append(0, z))[:-1]  # positions
            return p, ia[i], z

    def get_available_blocks(self, path, num_bands, band, modulations):
        # get available slots across the whole path
        # 1 if slot is available across all the links
        # zero if not
        available_slots = self.get_available_slots(
            self.k_shortest_paths[
                self.current_service.source, self.current_service.destination
            ][path], band
        )

        # getting the number of slots necessary for this service across this path
        slots = self.get_number_slots(
            self.k_shortest_paths[
                self.current_service.source, self.current_service.destination
            ][path], num_bands, band, modulations
        )

        # getting the blocks
        initial_indices, values, lengths = RMSAEnv.rle(available_slots)

        # selecting the indices where the block is available, i.e., equals to one
        available_indices = np.where(values == 1)

        # selecting the indices where the block has sufficient slots
        sufficient_indices = np.where(lengths >= slots)

        # getting the intersection, i.e., indices where the slots are available in sufficient quantity
        # and using only the J first indices
        final_indices = np.intersect1d(available_indices, sufficient_indices)[: self.j]

        return initial_indices[final_indices], lengths[final_indices]

    def get_number_slots(self, path: Path, num_bands, band, modulations) -> int:
        """
        Method that computes the number of spectrum slots necessary to accommodate the service request into the path.
        The method already adds the guardband.
        """
        max_reach = max(modulation['max_reach'] for modulation in modulations)
        if path.length > max_reach:
            return -1  # Path length exceeds max reach of all modulation formats
        modulation = self.get_modulation_format(path, num_bands, band, modulations)
        #print("Modulation", modulation)
        service_bit_rate = self.current_service.bit_rate
        number_of_slots = math.ceil(service_bit_rate / modulation['capacity']) + 1
        return number_of_slots
    
    def calculate_MF(self, modulations, length):
        for i in range(len(modulations) - 1):
            if length > modulations[i + 1]['max_reach']:
                if length <= modulations[i]['max_reach']:
                    return modulations[i]
        return modulations[len(modulations) - 1]
    
    def get_modulation_format(self, path: Path, num_bands, band, modulations):
        length = path.length
        if num_bands == 1:  # C band only
            modulation_format = self.calculate_MF(modulations, length)
        elif num_bands == 2:  # C + L band
            if band == self.BAND_CONFIG['C_BAND']['id']:  # C band
                modulation_format = self.calculate_MF(modulations, length)
            elif band == self.BAND_CONFIG['L_BAND']['id']:  # L band
                modulation_format = self.calculate_MF(modulations, length)

        return modulation_format 

    # Modulation format
    # [BPSK, QPSK, 8QAM, 16QAM]
    capacity = [12.5, 25, 37.5, 50]
    modulations = list()
    modulations.append({'modulation': 'PM_BPSK', 'capacity': capacity[0], 'max_reach': 40000})
    modulations.append({'modulation': 'PM_QPSK', 'capacity': capacity[1], 'max_reach': 2000})
    modulations.append({'modulation': 'PM_8QAM', 'capacity': capacity[2], 'max_reach': 1000})
    modulations.append({'modulation': 'PM_16QAM', 'capacity': capacity[3], 'max_reach': 500})



    def calculate_link_rms(self, link_idx: int, band: int):
        """
        Calculate RMS fragmentation factor for a specific link and band
        
        Args:
            link_idx: Index of the link in the topology
            band: Band ID (0 for C-band, 1 for L-band)
            
        Returns:
            float: RMS fragmentation factor for the link
        """
        try:
            # Get band slot range
            x, y = self.get_shift(band)
            
            # Get spectrum profile for this link and band
            num_edges = self.topology.number_of_edges()
            band_offset = num_edges * band
            offset = link_idx + band_offset
            
            link_spectrum = self.topology.graph["available_slots"][offset, x:y]
            
            # Calculate RMS from spectrum profile
            return self._calculate_rms_from_spectrum_profile(link_spectrum)
            
        except Exception as e:
            self.logger.debug(f"Error calculating RMS for link {link_idx}, band {band}: {e}")
            return 0.0

    def _calculate_rms_from_spectrum_profile(self, spectrum_profile):
        """
        Calculate RMS from spectrum profile using paper formula:
        RMS = (β × |A|) / √(Σ(αw²) / |A|)
        
        Args:
            spectrum_profile: 1D array where 1=available, 0=occupied
            
        Returns:
            float: RMS fragmentation factor
        """
        if len(spectrum_profile) == 0:
            return 0.0
        
        # Find maximum used spectrum slot (β)
        occupied_slots = np.where(spectrum_profile == 0)[0]
        if len(occupied_slots) == 0:
            return 0.0  # No fragmentation if no slots are occupied
        
        # β is the highest slot index that has been used + 1
        beta = occupied_slots[-1] + 1 if len(occupied_slots) > 0 else len(spectrum_profile)
        
        # Find spectrum islands (consecutive available slots) using RLE
        initial_indices, values, lengths = RMSAEnv.rle(spectrum_profile)
        
        # Get available blocks (where value == 1)
        available_indices = np.where(values == 1)[0]
        
        if len(available_indices) == 0:
            return float('inf')  # Maximum fragmentation - no available slots
        
        # Get widths of available blocks (spectrum islands)
        island_widths = lengths[available_indices]  # These are the αw values
        
        # Apply RMS formula: (β × |A|) / √(Σ(αw²) / |A|)
        A = len(island_widths)  # |A| - number of spectral fragments
        
        if A == 0:
            return float('inf')
        
        sum_of_squares = np.sum(island_widths ** 2)  # Σ(αw²)
        
        if sum_of_squares == 0:
            return 0.0
        
        # RMS formula
        rms_denominator = np.sqrt(sum_of_squares / A)
        rms_factor = (beta * A) / rms_denominator
        
        return rms_factor

    def calculate_network_fragmentation(self):
        """
        Calculate network-wide fragmentation as average of all link RMS values
        
        Returns:
            dict: Dictionary containing network fragmentation metrics
        """
        try:
            num_links = self.topology.number_of_edges()
            total_rms = 0.0
            valid_calculations = 0
            
            # Per-band fragmentation tracking
            band_rms_totals = {band: 0.0 for band in range(self.num_bands)}
            band_valid_counts = {band: 0 for band in range(self.num_bands)}
            
            # Calculate RMS for each link and each band
            for link_idx in range(num_links):
                for band in range(self.num_bands):
                    link_rms = self.calculate_link_rms(link_idx, band)
                    
                    # Only include finite RMS values
                    if not np.isinf(link_rms) and not np.isnan(link_rms):
                        total_rms += link_rms
                        valid_calculations += 1
                        
                        # Track per-band statistics
                        band_rms_totals[band] += link_rms
                        band_valid_counts[band] += 1
            
            # Calculate network fragmentation as average
            network_fragmentation = total_rms / valid_calculations if valid_calculations > 0 else 0.0
            
            # Calculate per-band fragmentation
            band_fragmentation = {}
            for band in range(self.num_bands):
                if band_valid_counts[band] > 0:
                    band_fragmentation[band] = band_rms_totals[band] / band_valid_counts[band]
                else:
                    band_fragmentation[band] = 0.0
            
            return {
                "network_fragmentation": network_fragmentation,
                "band_fragmentation": band_fragmentation,
                "total_links_calculated": valid_calculations,
                "expected_calculations": num_links * self.num_bands,
                "calculation_timestamp": self.current_time
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating network fragmentation: {e}")
            return {
                "network_fragmentation": 0.0,
                "band_fragmentation": {band: 0.0 for band in range(self.num_bands)},
                "error": str(e)
            }

    def _update_network_fragmentation(self):
        """
        Update network fragmentation metrics.
        Stores previous value before updating for reward calculation.
        Called after each allocation and deallocation.
        """
        # Store previous value before updating
        self.topology.graph["previous_network_fragmentation"] = self.topology.graph.get(
            "current_network_fragmentation", 0.0
        )
        
        # Calculate new fragmentation
        fragmentation_metrics = self.calculate_network_fragmentation()
        
        # Store current fragmentation for monitoring
        self.current_network_fragmentation = fragmentation_metrics["network_fragmentation"]
        self.current_band_fragmentation = fragmentation_metrics["band_fragmentation"]
        
        # Store in topology graph for access
        self.topology.graph["current_network_fragmentation"] = self.current_network_fragmentation
        self.topology.graph["current_band_fragmentation"] = self.current_band_fragmentation

    def _provision_path(self, path: Path, initial_slot, number_slots, band, at):
        """Modified to update network fragmentation after allocation"""
        
        if not self.is_path_free(path, initial_slot, number_slots, band):
            raise ValueError("Path doesn't have enough capacity")

        # Computing horizontal shift using centralized band configuration
        x = self.get_shift(band)[0]
        initial_slot_shift = initial_slot + x
        num_edges = self.topology.number_of_edges()
        band_offset_multiplier = num_edges * band

        # Cache service for efficiency
        current_service = self.current_service
        available_slots = self.topology.graph["available_slots"]
        path_nodes = path.node_list
        
        # For directed path, we only update the links in the direction of the path
        for i in range(len(path_nodes) - 1):
            node1, node2 = path_nodes[i], path_nodes[i + 1]
            # Get index of directed link
            link = self.topology[node1][node2]
            link_idx = link["index"]
            offset = link_idx + band_offset_multiplier
            
            # Update spectrum availability
            available_slots[offset, initial_slot_shift:initial_slot_shift + number_slots] = 0
            
            self.spectrum_slots_allocation[offset, initial_slot_shift:initial_slot_shift + number_slots] = current_service.service_id
            
            # Update link service lists
            link["services"].append(current_service)
            link["running_services"].append(current_service)

        # Update service and network information
        self.topology.graph["running_services"].append(current_service)
        current_service.path = path
        current_service.band = band
        current_service.initial_slot = initial_slot_shift
        current_service.number_slots = number_slots
        current_service.bandwidth = number_slots * 12.5e9
        current_service.center_frequency = self._calculate_center_frequency(self.current_service)
        
        # Update counters
        self.services_accepted += 1
        self.episode_services_accepted += 1
        
        # Update network fragmentation after allocation
        self._update_network_fragmentation()

    def _release_path(self, service: Service):
        """Modified to update network fragmentation after deallocation"""
        
        for i in range(len(service.path.node_list) - 1):
            node1, node2 = service.path.node_list[i], service.path.node_list[i + 1]
            # Get index of directed link
            link_idx = self.topology[node1][node2]["index"]
            
            # Release spectrum
            self.topology.graph["available_slots"][
                link_idx + (self.topology.number_of_edges() * service.band),
                service.initial_slot : service.initial_slot + service.number_slots
            ] = 1
            
            # Clear allocation
            self.spectrum_slots_allocation[
                link_idx + (self.topology.number_of_edges() * service.band),
                service.initial_slot : service.initial_slot + service.number_slots,
            ] = -1
            
            # Update service lists
            self.topology[node1][node2]["running_services"].remove(service)
            
        self.topology.graph["running_services"].remove(service)
        
        # Update network fragmentation after deallocation
        self._update_network_fragmentation()

   