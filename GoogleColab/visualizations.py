"""
Dashboard visualization functions for ReBuddy - AI Science Research Assistant
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from typing import List
from collections import defaultdict, Counter
import numpy as np

def create_similarity_score_histogram(docs: List, similarity_data: List, question: str, answer: str) -> go.Figure:
    """
    Create a histogram showing the distribution of similarity scores across all retrieved papers.
    
    Parameters:
    -----------
    docs : List
        List of SourceDocument objects used to generate the answer
    similarity_data : List
        List of (document, similarity_score) tuples from RAG retrieval
    question : str
        The user's original question
    answer : str
        The generated answer
    
    Returns:
    --------
    plotly.graph_objects.Figure
        Interactive histogram visualization
    """
    
    if not docs or not similarity_data:
        # Return empty figure if no documents
        fig = go.Figure()
        fig.add_annotation(
            text="No papers available for visualization",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="gray")
        )
        return fig
    
    # Create a mapping from document titles to similarity scores (titles are hashable)
    doc_to_similarity = {}
    
    for doc, similarity_score in similarity_data:
        # Find the corresponding SourceDocument by matching content
        for source_doc in docs:
            if (source_doc.abstract and doc.page_content in source_doc.abstract) or \
               (source_doc.content and doc.page_content in source_doc.content):
                doc_to_similarity[source_doc.title] = similarity_score
                break
    
    # Collect all similarity scores
    all_scores = []
    for doc in docs:
        if doc.title in doc_to_similarity:
            all_scores.append(doc_to_similarity[doc.title])
        else:
            # Fallback: use a small score for papers not in top chunks
            all_scores.append(0.05)
    
    if not all_scores:
        # Return empty figure if no scores
        fig = go.Figure()
        fig.add_annotation(
            text="No similarity scores available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="gray")
        )
        return fig
    
    # Create the histogram
    fig = go.Figure()
    
    fig.add_trace(go.Histogram(
        x=all_scores,
        nbinsx=100,  # Number of bins for better visualization
        marker_color='#1f77b4',
        opacity=0.8,
        hovertemplate='<b>Score Range:</b> %{x}<br><b>Number of Papers:</b> %{y}<extra></extra>'
    ))
    
    # Update layout
    fig.update_layout(
        title="Distribution of Similarity Scores<br><sub>Shows how papers cluster by relevance</sub>",
        xaxis_title="Similarity Score (0 → 1)",
        yaxis_title="Number of Papers (log scale)",
        plot_bgcolor='white',
        width=400,
        height=400,
        margin=dict(l=50, r=20, t=80, b=50),
        showlegend=False,
        yaxis=dict(type="log")
    )
    
    return fig

def create_year_distribution_histogram(docs: List, similarity_data: List, question: str, answer: str) -> go.Figure:
    """
    Create a histogram showing the year distribution of papers,
    with bar height corresponding to actual RAG retrieval similarity scores.
    
    Parameters:
    -----------
    docs : List
        List of SourceDocument objects used to generate the answer
    similarity_data : List
        List of (document, similarity_score) tuples from RAG retrieval
    question : str
        The user's original question
    answer : str
        The generated answer
    
    Returns:
    --------
    plotly.graph_objects.Figure
        Interactive histogram visualization
    """
    
    if not docs or not similarity_data:
        # Return empty figure if no documents
        fig = go.Figure()
        fig.add_annotation(
            text="No papers available for visualization",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="gray")
        )
        return fig
    
    # Create a mapping from document titles to similarity scores (titles are hashable)
    doc_to_similarity = {}
    for doc, similarity_score in similarity_data:
        # Find the corresponding SourceDocument by matching content
        for source_doc in docs:
            if (source_doc.abstract and doc.page_content in source_doc.abstract) or \
               (source_doc.content and doc.page_content in source_doc.content):
                doc_to_similarity[source_doc.title] = similarity_score
                break
    
    # Extract years and calculate contribution scores based on actual similarity
    year_contributions = defaultdict(float)
    
    for doc in docs:
        year = None
        
        # Try to extract year from different metadata fields
        if doc.metadata:
            # Try published_date first
            if doc.metadata.get("published_date"):
                try:
                    date_str = str(doc.metadata["published_date"])
                    # Handle different date formats
                    if len(date_str) >= 4:
                        year = int(date_str[:4])
                except:
                    pass
            
            # Try other date fields if available
            if not year and doc.metadata.get("date"):
                try:
                    date_str = str(doc.metadata["date"])
                    if len(date_str) >= 4:
                        year = int(date_str[:4])
                except:
                    pass
        
        if year and 1900 <= year <= 2030:  # Sanity check for year
            # Use actual RAG similarity score if available, otherwise small fallback
            if doc.title in doc_to_similarity:
                score = doc_to_similarity[doc.title] * 100  # Convert to 0-100 range
            else:
                score = 5  # Small fallback score
            
            # Add to year's total contribution
            year_contributions[year] += score
    
    if not year_contributions:
        # Return empty figure if no years found
        fig = go.Figure()
        fig.add_annotation(
            text="No publication years available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="gray")
        )
        return fig
    
    # Sort years and get contributions
    years = sorted(year_contributions.keys())
    contributions = [year_contributions[year] for year in years]
    
    # Create the histogram
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=years,
        y=contributions,
        marker_color='#1f77b4',
        opacity=0.8,
        text=[f'{c:.1f}' for c in contributions],
        textposition='outside',
        textfont=dict(size=10),
        hovertemplate='<b>Year:</b> %{x}<br><b>Total Contribution:</b> %{y:.1f}<extra></extra>'
    ))
    
    # Update layout
    fig.update_layout(
        title="Publication Year Distribution<br><sub>Bar height = RAG similarity score sum</sub>",
        xaxis_title="Publication Year",
        yaxis_title="Total Contribution Score",
        plot_bgcolor='white',
        width=400,
        height=400,
        margin=dict(l=50, r=20, t=80, b=50),
        showlegend=False
    )
    
    return fig

def create_journal_distribution_histogram(docs: List, similarity_data: List, question: str, answer: str) -> go.Figure:
    """
    Create a histogram showing the journal distribution of papers,
    with bar height corresponding to actual RAG retrieval similarity scores.
    
    Parameters:
    -----------
    docs : List
        List of SourceDocument objects used to generate the answer
    similarity_data : List
        List of (document, similarity_score) tuples from RAG retrieval
    question : str
        The user's original question
    answer : str
        The generated answer
    
    Returns:
    --------
    plotly.graph_objects.Figure
        Interactive histogram visualization
    """
    
    if not docs or not similarity_data:
        # Return empty figure if no documents
        fig = go.Figure()
        fig.add_annotation(
            text="No papers available for visualization",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="gray")
        )
        return fig
    
    # Create a mapping from document titles to similarity scores (titles are hashable)
    doc_to_similarity = {}
    for doc, similarity_score in similarity_data:
        # Find the corresponding SourceDocument by matching content
        for source_doc in docs:
            if (source_doc.abstract and doc.page_content in source_doc.abstract) or \
               (source_doc.content and doc.page_content in source_doc.content):
                doc_to_similarity[source_doc.title] = similarity_score
                break
    
    # Extract journals and calculate contribution scores based on actual similarity
    journal_contributions = defaultdict(float)
    
    for doc in docs:
        journal = None
        
        # Try to extract journal from metadata
        if doc.metadata:
            if doc.metadata.get("journal"):
                journal = doc.metadata["journal"]
            elif doc.metadata.get("container-title"):
                journal = doc.metadata["container-title"]
            elif doc.metadata.get("publication"):
                journal = doc.metadata["publication"]
        
        # If no journal found, use source as fallback
        if not journal:
            journal = doc.source
        
        # Use actual RAG similarity score if available, otherwise small fallback
        if doc.title in doc_to_similarity:
            score = doc_to_similarity[doc.title] * 100  # Convert to 0-100 range
        else:
            score = 5  # Small fallback score
        
        # Add to journal's total contribution
        journal_contributions[journal] += score
    
    if not journal_contributions:
        # Return empty figure if no journals found
        fig = go.Figure()
        fig.add_annotation(
            text="No journal information available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="gray")
        )
        return fig
    
    # Sort journals by contribution and get top ones
    sorted_journals = sorted(journal_contributions.items(), key=lambda x: x[1], reverse=True)
    top_journals = sorted_journals[:10]  # Show top 10
    
    journals = [item[0] for item in top_journals]
    contributions = [item[1] for item in top_journals]
    
    # Truncate long journal names for display
    display_journals = []
    for journal in journals:
        if len(journal) > 25:
            display_journals.append(journal[:22] + "...")
        else:
            display_journals.append(journal)
    
    # Create the histogram
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=display_journals,
        y=contributions,
        marker_color='#2ca02c',
        opacity=0.8,
        text=[f'{c:.1f}' for c in contributions],
        textposition='outside',
        textfont=dict(size=10),
        hovertemplate='<b>Journal:</b> %{fullData.x}<br><b>Total Contribution:</b> %{y:.1f}<extra></extra>',
        customdata=journals  # Store full names for hover
    ))
    
    # Update layout
    fig.update_layout(
        title="Journal/Source Distribution<br><sub>Bar height = RAG similarity score sum</sub>",
        xaxis_title="Journal/Source",
        yaxis_title="Total Contribution Score",
        plot_bgcolor='white',
        width=400,
        height=400,
        margin=dict(l=50, r=20, t=80, b=50),
        showlegend=False,
        xaxis=dict(tickangle=45)
    )
    
    return fig

def display_dashboard(docs: List, similarity_data: List, question: str, answer: str):
    """
    Display the complete dashboard with all three visualizations.
    
    Parameters:
    -----------
    docs : List
        List of SourceDocument objects used to generate the answer
    similarity_data : List
        List of (document, similarity_score) tuples from RAG retrieval
    question : str
        The user's original question
    answer : str
        The generated answer
    """
    
    st.markdown("---")
    st.markdown("## 📊 **Answer Generation Dashboard**")
    st.markdown("*Visualizing how the papers contributed to your answer based on actual RAG retrieval scores*")
    
    # Create three columns for the visualizations side by side
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Similarity score distribution histogram
        st.markdown("### 📊 Similarity Score Distribution")
        similarity_fig = create_similarity_score_histogram(docs, similarity_data, question, answer)
        st.plotly_chart(similarity_fig, use_container_width=True)
    
    with col2:
        # Year distribution histogram
        st.markdown("### 📅 Publication Year")
        year_fig = create_year_distribution_histogram(docs, similarity_data, question, answer)
        st.plotly_chart(year_fig, use_container_width=True)
    
    with col3:
        # Journal distribution histogram
        st.markdown("### 📚 Journal/Source")
        journal_fig = create_journal_distribution_histogram(docs, similarity_data, question, answer)
        st.plotly_chart(journal_fig, use_container_width=True)
    
    # Summary statistics below the plots
    st.markdown("---")
    st.markdown("### 📊 Summary Statistics")
    
    if docs:
        total_papers = len(docs)
        sources = Counter([doc.source for doc in docs])
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Papers Used", total_papers)
        with col2:
            st.metric("Unique Sources", len(sources))
        
        # Show source breakdown
        st.markdown("**Source Breakdown:**")
        for source, count in sources.most_common():
            st.markdown(f"- **{source}**: {count} papers")
        
        # Show year range if available
        years = []
        for doc in docs:
            if doc.metadata and doc.metadata.get("published_date"):
                try:
                    date_str = str(doc.metadata["published_date"])
                    if len(date_str) >= 4:
                        year = int(date_str[:4])
                        if 1900 <= year <= 2030:
                            years.append(year)
                except:
                    pass
        
        if years:
            with col3:
                st.metric("Year Range", f"{min(years)} - {max(years)}")
        
        # Add similarity score statistics
        if similarity_data:
            similarity_scores = [score for _, score in similarity_data]
            if similarity_scores:
                avg_score = sum(similarity_scores) / len(similarity_scores)
                max_score = max(similarity_scores)
                min_score = min(similarity_scores)
                
                st.markdown("**Similarity Score Analysis:**")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Average Score", f"{avg_score:.3f}")
                with col2:
                    st.metric("Highest Score", f"{max_score:.3f}")
                with col3:
                    st.metric("Lowest Score", f"{min_score:.3f}")
    else:
        st.info("No papers available for statistics")
    
    st.markdown("---")
