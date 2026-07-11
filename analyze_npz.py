#!/usr/bin/env python3
"""
NPZ File Analysis and Visualization Tool

This tool analyzes and visualizes .npz files containing cache hit ratio and utility data.

Usage:
    python analyze_npz.py <npz_file> [options]
    
Examples:
    python analyze_npz.py results_dehghan_lru_fig_5_mu.npz
    python analyze_npz.py results_dehghan_lru_fig_5_mu.npz --save-plots
    python analyze_npz.py results_dehghan_lru_fig_5_mu.npz --top 20
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys


def load_npz(file_path):
    """Load NPZ file and return data dictionary."""
    try:
        data = np.load(file_path)
        return data
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading file: {e}")
        sys.exit(1)


def print_file_info(data, file_path):
    """Print basic information about the NPZ file."""
    print("=" * 80)
    print(f"NPZ File Analysis: {file_path}")
    print("=" * 80)
    print(f"\nAvailable keys in file:")
    for key in data.keys():
        if isinstance(data[key], np.ndarray):
            print(f"  - {key:30s}: shape={data[key].shape}, dtype={data[key].dtype}")
        else:
            print(f"  - {key:30s}: {type(data[key])}, value={data[key]}")
    print()


def print_summary_statistics(data):
    """Print summary statistics from the data."""
    print("=" * 80)
    print("Summary Statistics")
    print("=" * 80)
    
    # Overall statistics
    if 'mean_cache_hit_ratio' in data:
        print(f"Mean Cache Hit Ratio: {data['mean_cache_hit_ratio']:.6f}")
    
    if 'total_utility' in data:
        print(f"Total Utility: {data['total_utility']:.6f}")
    
    # Per-content statistics
    if 'hit_probs' in data:
        hit_probs = data['hit_probs']
        if len(hit_probs) > 0:
            print(f"\nCache Hit Ratio Statistics:")
            print(f"  Min:     {np.min(hit_probs):.6f}")
            print(f"  Max:     {np.max(hit_probs):.6f}")
            print(f"  Mean:    {np.mean(hit_probs):.6f}")
            print(f"  Median:  {np.median(hit_probs):.6f}")
            print(f"  Std Dev: {np.std(hit_probs):.6f}")
        else:
            print(f"\nCache Hit Ratio Statistics: No data available (empty array)")
    
    if 'hit_probs_utility' in data:
        utilities = data['hit_probs_utility']
        if len(utilities) > 0:
            print(f"\nUtility Statistics:")
            print(f"  Min:     {np.min(utilities):.6f}")
            print(f"  Max:     {np.max(utilities):.6f}")
            print(f"  Mean:    {np.mean(utilities):.6f}")
            print(f"  Median:  {np.median(utilities):.6f}")
            print(f"  Std Dev: {np.std(utilities):.6f}")
            print(f"  Sum:     {np.sum(utilities):.6f}")
        else:
            print(f"\nUtility Statistics: No data available (empty array)")
    
    if 'request_counts' in data:
        requests = data['request_counts']
        if len(requests) > 0:
            print(f"\nRequest Count Statistics:")
            print(f"  Total:   {np.sum(requests)}")
            print(f"  Min:     {np.min(requests)}")
            print(f"  Max:     {np.max(requests)}")
            print(f"  Mean:    {np.mean(requests):.2f}")
            print(f"  Median:  {np.median(requests):.2f}")
        else:
            print(f"\nRequest Count Statistics: No data available (empty array)")
    
    if 'hit_counts' in data:
        hits = data['hit_counts']
        if len(hits) > 0:
            print(f"\nHit Count Statistics:")
            print(f"  Total:   {np.sum(hits)}")
            print(f"  Min:     {np.min(hits)}")
            print(f"  Max:     {np.max(hits)}")
            print(f"  Mean:    {np.mean(hits):.2f}")
            print(f"  Median:  {np.median(hits):.2f}")
        else:
            print(f"\nHit Count Statistics: No data available (empty array)")
    
    print()


def print_all_contents(data, output_file=None):
    """Print all contents data to console or file."""
    if 'is_' not in data or 'hit_probs' not in data:
        print("Required data not available for content analysis.")
        return
    
    if len(data['is_']) == 0:
        print("No content data available (empty arrays).")
        return
    
    content_ids = data['is_']
    hit_probs = data['hit_probs']
    
    print("=" * 80)
    print(f"All Contents Data ({len(content_ids)} contents)")
    print("=" * 80)
    
    # Prepare output
    output_lines = []
    header = f"{'ID':<8}{'Hit Ratio':<15}{'Utility':<15}{'Requests':<12}{'Hits':<12}"
    output_lines.append(header)
    output_lines.append("-" * 80)
    
    for idx, content_id in enumerate(content_ids):
        hit_ratio = hit_probs[idx]
        utility = data['hit_probs_utility'][idx] if 'hit_probs_utility' in data else 0.0
        requests = data['request_counts'][idx] if 'request_counts' in data else 0
        hits = data['hit_counts'][idx] if 'hit_counts' in data else 0
        
        line = f"{content_id:<8}{hit_ratio:<15.6f}{utility:<15.6f}{requests:<12}{hits:<12}"
        output_lines.append(line)
    
    # Print or save to file
    if output_file:
        with open(output_file, 'w') as f:
            for line in output_lines:
                f.write(line + '\n')
        print(f"Full data written to: {output_file}")
        print(f"Total: {len(content_ids)} contents")
    else:
        # Print to console (with pagination hint)
        if len(output_lines) > 50:
            print(f"Showing first 20 and last 20 of {len(content_ids)} contents")
            print("(Use --full-output FILE to save all data to file)\n")
            for line in output_lines[:22]:  # header + separator + 20 lines
                print(line)
            print("...")
            for line in output_lines[-20:]:
                print(line)
        else:
            for line in output_lines:
                print(line)
    
    print()


def print_top_contents(data, top_n=10):
    """Print top N contents by different metrics."""
    print("=" * 80)
    print(f"Top {top_n} Contents Analysis")
    print("=" * 80)
    
    if 'is_' not in data or 'hit_probs' not in data:
        print("Required data not available for content analysis.")
        return
    
    if len(data['is_']) == 0 or len(data['hit_probs']) == 0:
        print("No content data available (empty arrays).")
        return
    
    content_ids = data['is_']
    hit_probs = data['hit_probs']
    
    # Top by hit ratio
    top_indices = np.argsort(hit_probs)[-top_n:][::-1]
    print(f"\nTop {top_n} Contents by Cache Hit Ratio:")
    print(f"{'Rank':<6}{'Content ID':<12}{'Hit Ratio':<15}{'Utility':<15}{'Requests':<12}{'Hits':<12}")
    print("-" * 80)
    
    for rank, idx in enumerate(top_indices, 1):
        content_id = content_ids[idx]
        hit_ratio = hit_probs[idx]
        utility = data['hit_probs_utility'][idx] if 'hit_probs_utility' in data else 0.0
        requests = data['request_counts'][idx] if 'request_counts' in data else 0
        hits = data['hit_counts'][idx] if 'hit_counts' in data else 0
        print(f"{rank:<6}{content_id:<12}{hit_ratio:<15.6f}{utility:<15.6f}{requests:<12}{hits:<12}")
    
    # Bottom by hit ratio
    bottom_indices = np.argsort(hit_probs)[:top_n]
    print(f"\nBottom {top_n} Contents by Cache Hit Ratio:")
    print(f"{'Rank':<6}{'Content ID':<12}{'Hit Ratio':<15}{'Utility':<15}{'Requests':<12}{'Hits':<12}")
    print("-" * 80)
    
    for rank, idx in enumerate(bottom_indices, 1):
        content_id = content_ids[idx]
        hit_ratio = hit_probs[idx]
        utility = data['hit_probs_utility'][idx] if 'hit_probs_utility' in data else 0.0
        requests = data['request_counts'][idx] if 'request_counts' in data else 0
        hits = data['hit_counts'][idx] if 'hit_counts' in data else 0
        print(f"{rank:<6}{content_id:<12}{hit_ratio:<15.6f}{utility:<15.6f}{requests:<12}{hits:<12}")
    
    # Top by utility
    if 'hit_probs_utility' in data:
        utilities = data['hit_probs_utility']
        top_utility_indices = np.argsort(utilities)[-top_n:][::-1]
        print(f"\nTop {top_n} Contents by Utility:")
        print(f"{'Rank':<6}{'Content ID':<12}{'Utility':<15}{'Hit Ratio':<15}{'Requests':<12}{'Hits':<12}")
        print("-" * 80)
        
        for rank, idx in enumerate(top_utility_indices, 1):
            content_id = content_ids[idx]
            utility = utilities[idx]
            hit_ratio = hit_probs[idx]
            requests = data['request_counts'][idx] if 'request_counts' in data else 0
            hits = data['hit_counts'][idx] if 'hit_counts' in data else 0
            print(f"{rank:<6}{content_id:<12}{utility:<15.6f}{hit_ratio:<15.6f}{requests:<12}{hits:<12}")
    
    # Top by request count
    if 'request_counts' in data:
        requests = data['request_counts']
        top_request_indices = np.argsort(requests)[-top_n:][::-1]
        print(f"\nTop {top_n} Contents by Request Count:")
        print(f"{'Rank':<6}{'Content ID':<12}{'Requests':<12}{'Hits':<12}{'Hit Ratio':<15}{'Utility':<15}")
        print("-" * 80)
        
        for rank, idx in enumerate(top_request_indices, 1):
            content_id = content_ids[idx]
            request_count = requests[idx]
            hit_count = data['hit_counts'][idx] if 'hit_counts' in data else 0
            hit_ratio = hit_probs[idx]
            utility = data['hit_probs_utility'][idx] if 'hit_probs_utility' in data else 0.0
            print(f"{rank:<6}{content_id:<12}{request_count:<12}{hit_count:<12}{hit_ratio:<15.6f}{utility:<15.6f}")
    
    print()


def create_visualizations(data, file_path, save_plots=False, top_n=None):
    """Create visualizations for the data."""
    file_stem = Path(file_path).stem
    
    if 'is_' not in data or 'hit_probs' not in data:
        print("Required data not available for visualization.")
        return
    
    content_ids = data['is_']
    hit_probs = data['hit_probs']
    
    # If top_n is specified, only plot top N contents
    if top_n and len(content_ids) > top_n:
        # Sort by hit_probs and take top N
        top_indices = np.argsort(hit_probs)[-top_n:][::-1]
        content_ids = content_ids[top_indices]
        hit_probs = hit_probs[top_indices]
        plot_title_suffix = f" (Top {top_n})"
    else:
        plot_title_suffix = ""
    
    # Create figure with multiple subplots
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Cache Hit Ratio by Content ID
    ax1 = plt.subplot(3, 2, 1)
    ax1.plot(content_ids, hit_probs, 'o-', markersize=3, linewidth=1)
    ax1.set_xlabel('Content ID')
    ax1.set_ylabel('Cache Hit Ratio')
    ax1.set_title(f'Cache Hit Ratio by Content{plot_title_suffix}')
    ax1.grid(True, alpha=0.3)
    
    # 2. Cache Hit Ratio Distribution (Histogram)
    ax2 = plt.subplot(3, 2, 2)
    ax2.hist(data['hit_probs'], bins=50, edgecolor='black', alpha=0.7)
    ax2.set_xlabel('Cache Hit Ratio')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Cache Hit Ratio Distribution')
    ax2.grid(True, alpha=0.3)
    
    # 3. Utility by Content ID
    if 'hit_probs_utility' in data:
        utilities = data['hit_probs_utility']
        if top_n and len(data['is_']) > top_n:
            utilities = utilities[top_indices]
        
        ax3 = plt.subplot(3, 2, 3)
        ax3.plot(content_ids, utilities, 'o-', markersize=3, linewidth=1, color='green')
        ax3.set_xlabel('Content ID')
        ax3.set_ylabel('Utility')
        ax3.set_title(f'Utility by Content{plot_title_suffix}')
        ax3.grid(True, alpha=0.3)
        
        # 4. Utility Distribution (Histogram)
        ax4 = plt.subplot(3, 2, 4)
        ax4.hist(data['hit_probs_utility'], bins=50, edgecolor='black', alpha=0.7, color='green')
        ax4.set_xlabel('Utility')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Utility Distribution')
        ax4.grid(True, alpha=0.3)
    
    # 5. Request Count by Content ID
    if 'request_counts' in data:
        requests = data['request_counts']
        if top_n and len(data['is_']) > top_n:
            requests = requests[top_indices]
        
        ax5 = plt.subplot(3, 2, 5)
        ax5.bar(content_ids, requests, alpha=0.7, color='orange')
        ax5.set_xlabel('Content ID')
        ax5.set_ylabel('Request Count')
        ax5.set_title(f'Request Count by Content{plot_title_suffix}')
        ax5.grid(True, alpha=0.3)
    
    # 6. Hit Ratio vs Request Count (Scatter)
    if 'request_counts' in data:
        ax6 = plt.subplot(3, 2, 6)
        scatter = ax6.scatter(data['request_counts'], data['hit_probs'], 
                            alpha=0.6, c=data['hit_probs_utility'] if 'hit_probs_utility' in data else None,
                            cmap='viridis')
        ax6.set_xlabel('Request Count')
        ax6.set_ylabel('Cache Hit Ratio')
        ax6.set_title('Cache Hit Ratio vs Request Count')
        ax6.grid(True, alpha=0.3)
        if 'hit_probs_utility' in data:
            cbar = plt.colorbar(scatter, ax=ax6)
            cbar.set_label('Utility')
    
    plt.tight_layout()
    
    if save_plots:
        output_file = f"{file_stem}_analysis.png"
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"\nPlot saved to: {output_file}")
    else:
        plt.show()
    
    plt.close()


def export_to_csv(data, file_path):
    """Export data to CSV file."""
    if 'is_' not in data or 'hit_probs' not in data:
        print("Required data not available for CSV export.")
        return
    
    file_stem = Path(file_path).stem
    output_file = f"{file_stem}_data.csv"
    
    content_ids = data['is_']
    hit_probs = data['hit_probs']
    
    with open(output_file, 'w') as f:
        # Write header
        header = ['content_id', 'hit_ratio']
        if 'hit_probs_utility' in data:
            header.append('utility')
        if 'request_counts' in data:
            header.append('request_count')
        if 'hit_counts' in data:
            header.append('hit_count')
        f.write(','.join(header) + '\n')
        
        # Write data
        for i, content_id in enumerate(content_ids):
            row = [str(content_id), f"{hit_probs[i]:.6f}"]
            if 'hit_probs_utility' in data:
                row.append(f"{data['hit_probs_utility'][i]:.6f}")
            if 'request_counts' in data:
                row.append(str(data['request_counts'][i]))
            if 'hit_counts' in data:
                row.append(str(data['hit_counts'][i]))
            f.write(','.join(row) + '\n')
    
    print(f"Data exported to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Analyze and visualize NPZ files containing cache hit ratio and utility data.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python analyze_npz.py results_dehghan_lru_fig_5_mu.npz
  python analyze_npz.py results_dehghan_lru_fig_5_mu.npz --save-plots
  python analyze_npz.py results_dehghan_lru_fig_5_mu.npz --top 20 --export-csv
  python analyze_npz.py results_dehghan_lru_fig_5_mu.npz --show-all
  python analyze_npz.py results_dehghan_lru_fig_5_mu.npz --full-output all_contents.txt
        """
    )
    
    parser.add_argument('file', help='Path to NPZ file')
    parser.add_argument('--save-plots', action='store_true', 
                       help='Save plots to file instead of displaying')
    parser.add_argument('--top', type=int, metavar='N',
                       help='Show/plot only top N contents')
    parser.add_argument('--export-csv', action='store_true',
                       help='Export data to CSV file')
    parser.add_argument('--no-plot', action='store_true',
                       help='Skip plotting (only show statistics)')
    parser.add_argument('--show-all', action='store_true',
                       help='Show all contents (not just top N)')
    parser.add_argument('--full-output', type=str, metavar='FILE',
                       help='Save full content list to specified file')
    
    args = parser.parse_args()
    
    # Load data
    data = load_npz(args.file)
    
    # Print file information
    print_file_info(data, args.file)
    
    # Print summary statistics
    print_summary_statistics(data)
    
    # Print all contents if requested
    if args.show_all:
        print_all_contents(data)
    
    # Print full output to file if requested
    if args.full_output:
        print_all_contents(data, output_file=args.full_output)
    
    # Print top contents
    top_n = args.top if args.top else 10
    print_top_contents(data, top_n=top_n)
    
    # Create visualizations
    if not args.no_plot:
        create_visualizations(data, args.file, save_plots=args.save_plots, top_n=args.top)
    
    # Export to CSV if requested
    if args.export_csv:
        export_to_csv(data, args.file)
    
    print("=" * 80)
    print("Analysis complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()

