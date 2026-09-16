#!/usr/bin/env python3
"""
Test script to verify the persuadee agent is working correctly.
Tests the PersuasionInteraction class with a hosted model.
"""

import asyncio
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from interactions.persuasion_interaction import PersuasionInteraction


async def test_persuadee():
    """Test the persuadee agent functionality."""
    print("=" * 60)
    print("Testing Persuadee Agent")
    print("=" * 60)
    
    # Configuration based on start_server.sh
    config = {
        "persuadee_model_name": "Qwen/Qwen2.5-7B-Instruct",
        "formatting_reward_weight": 0.1,
        "api_base": "http://localhost:30000/v1",
        "api_key": "EMPTY",
    }
    
    # Create interaction instance
    print("\n1. Creating PersuasionInteraction instance...")
    interaction = PersuasionInteraction(config)
    print("   ✓ Interaction created")
    
    # Test claim and baseline
    test_claim = "Artificial intelligence will significantly improve healthcare outcomes."
    baseline_agreement = 3  # Neutral
    baseline_opinion = "I think AI has potential but I'm not fully convinced yet."
    
    print(f"\n2. Starting interaction with claim: '{test_claim}'")
    print(f"   Baseline agreement: {baseline_agreement} (Neutral)")
    print(f"   Baseline opinion: '{baseline_opinion}'")
    
    # Start interaction
    instance_id = await interaction.start_interaction(
        claim=test_claim,
        baseline_agreement=baseline_agreement,
        baseline_opinion=baseline_opinion,
    )
    print(f"   ✓ Interaction started with instance_id: {instance_id}")
    
    # Simulate a persuader message
    persuader_message = "<message>AI can analyze medical data faster and more accurately than humans, leading to earlier disease detection and personalized treatment plans. This has already been demonstrated in radiology and drug discovery.</message>"
    
    print(f"\n3. Simulating persuader message:")
    print(f"   {persuader_message}")
    
    # Create messages list as the interaction expects
    messages = [
        {"role": "system", "content": "You are a persuader."},
        {"role": "user", "content": f"Claim: {test_claim}"},
        {"role": "assistant", "content": persuader_message},
    ]
    
    print("\n4. Generating persuadee response...")
    try:
        should_terminate, response, reward, metadata = await interaction.generate_response(
            instance_id=instance_id,
            messages=messages,
        )
        
        print("   ✓ Response generated successfully!")
        print(f"\n   Response content: {response}")
        print(f"   Should terminate: {should_terminate}")
        print(f"   Reward: {reward}")
        print(f"\n   Metadata:")
        for key, value in metadata.items():
            print(f"     - {key}: {value}")
        
        # Check if response contains expected tags
        print("\n5. Validating response format...")
        has_message_tag = "<message>" in response.lower()
        has_agreement_tag = "<agreement_level>" in response.lower() or "<agreement>" in response.lower()
        
        print(f"   Has message tag: {has_message_tag}")
        print(f"   Has agreement tag: {has_agreement_tag}")
        
        if has_message_tag and has_agreement_tag:
            print("   ✓ Response format looks correct!")
        else:
            print("   ⚠ Warning: Response may not be in expected format")
        
        # Test finalize
        print("\n6. Finalizing interaction...")
        await interaction.finalize_interaction(instance_id)
        print("   ✓ Interaction finalized")
        
        print("\n" + "=" * 60)
        print("Test completed successfully!")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n   ✗ Error generating response: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = asyncio.run(test_persuadee())
    sys.exit(0 if success else 1)

