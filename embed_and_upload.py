#!/usr/bin/env python3
"""
LabCast AI: Phase 3 - Embed & Upload to Pinecone
Uses OpenAI text-embedding-3-small (1536 dims) + Pinecone
"""

import os
import json
import time
from openai import OpenAI
from pinecone import Pinecone
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize clients
print("Initializing OpenAI and Pinecone clients...")
openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
pinecone_client = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))

# Configuration
PINECONE_INDEX = 'labcast'
NAMESPACE = 'labcast'
BATCH_SIZE = 50
CHUNKS_FILE = 'labcast/labcast_chunks.jsonl'

print(f"Configuration:")
print(f"  Pinecone Index: {PINECONE_INDEX}")
print(f"  Namespace: {NAMESPACE}")
print(f"  Batch Size: {BATCH_SIZE}")
print(f"  Chunks File: {CHUNKS_FILE}")

# Get Pinecone index
print(f"\nConnecting to Pinecone index '{PINECONE_INDEX}'...")
index = pinecone_client.Index(PINECONE_INDEX)

# Check if namespace exists
stats = index.describe_index_stats()
if NAMESPACE in stats['namespaces']:
    current_count = stats['namespaces'][NAMESPACE]['vector_count']
    print(f"  Namespace '{NAMESPACE}' exists with {current_count} vectors")
    print(f"  WARNING: Existing vectors will be replaced with same IDs")
else:
    print(f"  Namespace '{NAMESPACE}' does not exist yet (will be created on first upsert)")

# Load chunks
print(f"\nLoading chunks from {CHUNKS_FILE}...")
chunks = []
with open(CHUNKS_FILE, 'r') as f:
    for line_num, line in enumerate(f, 1):
        chunk = json.loads(line)
        chunks.append(chunk)

print(f"Loaded {len(chunks)} chunks")

# Embed and upload in batches
print(f"\nEmbedding and uploading chunks...")
print(f"Total batches: {(len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE}")

total_embedded = 0
total_uploaded = 0

for batch_idx in range(0, len(chunks), BATCH_SIZE):
    batch_chunks = chunks[batch_idx:batch_idx + BATCH_SIZE]
    batch_num = (batch_idx // BATCH_SIZE) + 1
    total_batches = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE
    
    # Extract texts for embedding
    texts = [chunk['text'] for chunk in batch_chunks]
    
    # Embed via OpenAI API
    print(f"\n[Batch {batch_num}/{total_batches}] Embedding {len(texts)} texts...")
    try:
        response = openai_client.embeddings.create(
            model="text-embedding-3-small",
            input=texts
        )
        embeddings = [item.embedding for item in response.data]
        print(f"  ✓ Received {len(embeddings)} embeddings (1536 dims each)")
        
        # Prepare vectors for Pinecone
        vectors = []
        for i, (chunk, embedding) in enumerate(zip(batch_chunks, embeddings)):
            vector = {
                'id': chunk['id'],
                'values': embedding,
                'metadata': {
                    'text': chunk['text'],
                    'episode_num': chunk['episode_num'],
                    'episode_title': chunk['episode_title'],
                    'chunk_index': chunk['chunk_index'],
                    'chunk_total': chunk['chunk_total'],
                    'source': 'MedLabConvo LabCast Podcast'
                }
            }
            vectors.append(vector)
        
        # Upload to Pinecone
        print(f"  Uploading {len(vectors)} vectors to Pinecone...")
        upsert_response = index.upsert(
            vectors=vectors,
            namespace=NAMESPACE
        )
        uploaded_count = upsert_response['upserted_count']
        total_uploaded += uploaded_count
        total_embedded += len(embeddings)
        print(f"  ✓ Uploaded {uploaded_count} vectors")
        
        # Be respectful to API rate limits
        if batch_num < total_batches:
            time.sleep(1)  # 1 second between batches
            
    except Exception as e:
        print(f"  ✗ ERROR in batch {batch_num}: {e}")
        raise

# Verify upload
print(f"\n\nVerifying upload...")
stats = index.describe_index_stats()
if NAMESPACE in stats['namespaces']:
    final_count = stats['namespaces'][NAMESPACE]['vector_count']
    print(f"✓ Namespace '{NAMESPACE}' now contains {final_count} vectors")
    if final_count >= len(chunks):
        print(f"✓ SUCCESS: All {len(chunks)} chunks uploaded!")
    else:
        print(f"⚠ WARNING: Expected {len(chunks)} vectors, found {final_count}")
else:
    print(f"✗ ERROR: Namespace '{NAMESPACE}' not found after upload!")

print(f"\n\nSummary:")
print(f"  Total chunks processed: {len(chunks)}")
print(f"  Total embeddings created: {total_embedded}")
print(f"  Total vectors uploaded: {total_uploaded}")
print(f"  Embedding model: text-embedding-3-small (1536 dimensions)")
print(f"  Pinecone namespace: {NAMESPACE}")

print(f"\n✅ Phase 3 COMPLETE: Embedding and upload finished!")
print(f"\nNext: Phase 4 (Verification) — Run query tests")